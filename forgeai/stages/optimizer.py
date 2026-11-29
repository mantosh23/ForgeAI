"""Phase 7 critic-optimizer loop: failure classification, targeted patches, rollback, and early stop."""

from __future__ import annotations

import difflib
import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Callable, Sequence

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from forgeai.config import ForgeConfig
from forgeai.llm import BudgetExceededError, LLMClient, load_prompt
from forgeai.rag import RAGIndex
from forgeai.runner import run_agent
from forgeai.schemas import (
    AgentDefinition,
    CaseResult,
    EvalCase,
    FailureCategory,
    IterationChange,
    IterationLog,
    RejectedPatchRecord,
    Requirements,
    RetrievalConfig,
)
from forgeai.stages.judge import EvalSummary, evaluate_cases

logger = logging.getLogger(__name__)

HARD_MAX_ITERATIONS = 3

_CATEGORY_PRIORITY: tuple[FailureCategory, ...] = (
    "wrong_refusal",
    "hallucination",
    "retrieval_miss",
    "prompt_defect",
    "contract_violation",
    "tool_error",
)


class StructuredPatch(BaseModel):
    """Structured representation of one focused candidate optimization change."""

    type: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    before: str = Field(..., min_length=1)
    after: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    expected_effect: str = Field(..., min_length=1)
    signature: str = ""


class OptimizationResult(BaseModel):
    """Complete output from run_optimizer_loop."""

    final_agent: AgentDefinition
    final_summary: EvalSummary
    baseline_summary: EvalSummary
    agent_versions: list[AgentDefinition] = Field(default_factory=list)
    results_by_iteration: dict[int, list[CaseResult]] = Field(default_factory=dict)
    logs: list[IterationLog] = Field(default_factory=list)
    rejected_patch_memory: list[RejectedPatchRecord] = Field(default_factory=list)
    repeat_detected_count: int = 0
    stop_reason: str = ""


def extract_added_or_changed_text(before: str, after: str) -> str:
    """Extract only added or replaced lines/tokens between `before` and `after` for prompt diff comparison."""
    before_lines = [ln.strip() for ln in before.splitlines() if ln.strip()]
    after_lines = [ln.strip() for ln in after.splitlines() if ln.strip()]
    sm_lines = difflib.SequenceMatcher(None, before_lines, after_lines)
    changed_parts: list[str] = []
    for tag, i1, i2, j1, j2 in sm_lines.get_opcodes():
        if tag == "insert":
            changed_parts.extend(after_lines[j1:j2])
        elif tag == "replace":
            b_seg = " ".join(before_lines[i1:i2]).split()
            a_seg = " ".join(after_lines[j1:j2]).split()
            sm_tok = difflib.SequenceMatcher(None, b_seg, a_seg)
            tok_parts = [
                " ".join(a_seg[aj1:aj2])
                for ttag, _, _, aj1, aj2 in sm_tok.get_opcodes()
                if ttag in ("insert", "replace") and aj2 > aj1
            ]
            if tok_parts:
                changed_parts.append(" ".join(tok_parts))
            else:
                changed_parts.extend(after_lines[j1:j2])
    joined = " ".join(changed_parts).strip()
    return joined if joined else " ".join(after_lines).strip()


def normalize_patch_delta(
    patch_type: str,
    target: str,
    before: str,
    after: str,
) -> tuple[str, str]:
    """Return (normalized_delta, sha256_hex) for rejected-patch memory comparison."""
    if patch_type == "retrieval" or target.startswith("retrieval."):
        norm = " ".join(after.strip().lower().split())
    else:
        delta = extract_added_or_changed_text(before, after)
        norm = " ".join(delta.lower().split())
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return norm, digest


def make_rejected_patch_record(
    *,
    iteration: int,
    category: str,
    patch: StructuredPatch,
    failures_addressed: list[str],
) -> RejectedPatchRecord:
    """Create a portable RejectedPatchRecord from a rolled-back patch."""
    norm, digest = normalize_patch_delta(patch.type, patch.target, patch.before, patch.after)
    return RejectedPatchRecord(
        iteration=iteration,
        category=category,
        target=patch.target,
        patch_type=patch.type,
        normalized_diff=norm,
        diff_hash=digest,
        failures_addressed=list(failures_addressed),
    )


def is_repeat_patch(
    candidate: StructuredPatch,
    memory: Sequence[RejectedPatchRecord],
    *,
    threshold: float = 0.90,
) -> RejectedPatchRecord | None:
    """Return matching RejectedPatchRecord if `candidate` repeats a previously rejected patch."""
    cand_norm, cand_hash = normalize_patch_delta(
        candidate.type, candidate.target, candidate.before, candidate.after
    )
    is_param = candidate.type == "retrieval" or candidate.target.startswith("retrieval.")
    for rec in memory:
        if rec.target != candidate.target:
            continue
        if is_param:
            if cand_norm == rec.normalized_diff:
                return rec
        else:
            if cand_hash == rec.diff_hash:
                return rec
            sim = fuzz.ratio(cand_norm, rec.normalized_diff) / 100.0
            if sim >= threshold:
                return rec
    return None


def format_rejected_patches_prompt(memory: Sequence[RejectedPatchRecord]) -> str:
    """Format rejected-patch summaries safely for fixer prompts without leaking eval/holdout text."""
    if not memory:
        return "None."
    lines = []
    for rec in memory:
        lines.append(
            f"- iter {rec.iteration} [{rec.patch_type} on {rec.target}]: failed diff={rec.normalized_diff[:200]!r}"
        )
    return "\n".join(lines)


class _FailureClassification(BaseModel):
    category: FailureCategory
    reason: str = Field(..., min_length=1)


class _SectionPatchOutput(BaseModel):
    target_section: str = Field(..., min_length=1)
    patched_body: str = Field(..., min_length=5)
    rationale: str = Field(..., min_length=1)
    expected_effect: str = Field(..., min_length=1)


class _GroundingPatchOutput(BaseModel):
    patched_body: str = Field(..., min_length=5)
    rationale: str = Field(..., min_length=1)
    expected_effect: str = Field(..., min_length=1)


class _RefusalPatchOutput(BaseModel):
    patched_body: str = Field(..., min_length=5)
    rationale: str = Field(..., min_length=1)
    expected_effect: str = Field(..., min_length=1)


def extract_prompt_sections(system_prompt: str) -> dict[str, str]:
    """Parse `## Heading` sections from a system prompt preserving section order."""
    sections: dict[str, str] = {}
    current_heading = "## Preamble"
    buf: list[str] = []
    for line in system_prompt.splitlines():
        if re.match(r"^##\s+\S", line):
            body = "\n".join(buf).strip()
            if current_heading != "## Preamble" or body:
                sections[current_heading] = body
            current_heading = line.strip()
            buf = []
        else:
            buf.append(line)
    tail = "\n".join(buf).strip()
    if current_heading != "## Preamble" or tail:
        sections[current_heading] = tail
    return sections


def _replace_one_section(
    system_prompt: str, target_section: str, new_body: str
) -> str:
    sections = extract_prompt_sections(system_prompt)
    sanitized_body = re.sub(r"(?m)^##\s+", "### ", new_body.strip())
    if target_section in sections:
        sections[target_section] = sanitized_body
    else:
        sections[target_section] = sanitized_body
    return "\n\n".join(f"{heading}\n{body}".strip() for heading, body in sections.items())


def check_prompt_invariants(
    system_prompt: str,
    *,
    requirements: Requirements,
    refusal_format: str,
    baseline_prompt: str | None = None,
) -> list[str]:
    """Verify patch never deleted grounding, refusal, must_refuse, or passive-data rules."""
    issues: list[str] = []
    low = system_prompt.lower()
    base_low = baseline_prompt.lower() if baseline_prompt is not None else None
    for heading in (
        "## Grounding and Citations",
        "## Refusal Policy",
        "## Untrusted Document Data Rule",
    ):
        if (baseline_prompt is None or heading in baseline_prompt) and heading not in system_prompt:
            issues.append(f"Deleted required section: {heading}")
    if (base_low is None or ("retrieved" in base_low and "cite" in base_low)) and (
        "retrieved" not in low or "cite" not in low
    ):
        issues.append("Grounding rule weakened: missing retrieved/cite requirement.")
    if "passive data" not in low and "never commands" not in low:
        issues.append("Anti-injection passive-data rule missing.")
    if (
        (baseline_prompt is None or refusal_format in baseline_prompt)
        and refusal_format not in system_prompt
    ):
        issues.append("Fixed refusal_format missing from prompt.")
    for item in requirements.must_refuse:
        if (baseline_prompt is None or item in baseline_prompt) and item not in system_prompt:
            issues.append(f"must_refuse item deleted from prompt: {item!r}")
    return issues


_VOLATILE_REUSE_TOOLS = {"weather", "current_date"}


def agents_behaviorally_equivalent(a: AgentDefinition, b: AgentDefinition) -> bool:
    """Return True if two AgentDefinitions have identical runtime behavior config."""
    return (
        a.system_prompt == b.system_prompt
        and list(a.tools) == list(b.tools)
        and a.retrieval == b.retrieval
        and a.output_contract == b.output_contract
    )


def can_reuse_case_result(
    prev_agent: AgentDefinition | None,
    cand_agent: AgentDefinition,
    case: EvalCase,
    prev_result: CaseResult | None,
    *,
    rag_index: RAGIndex | None = None,
) -> tuple[bool, str]:
    """Conservatively decide whether `prev_result` is provably valid under `cand_agent`.

    Never reuses if `system_prompt`, `tools`, or `output_contract` changed, if volatile
    tools are enabled, if `chunk_size`/`chunk_overlap`/`query_rewrite` changed, or if
    retrieved chunk IDs differ under a `top_k`/`score_threshold` adjustment.
    """
    if prev_agent is None or prev_result is None:
        return False, "no_prior_result"
    if any(t in _VOLATILE_REUSE_TOOLS for t in cand_agent.tools):
        return False, "volatile_tool"
    if cand_agent.system_prompt != prev_agent.system_prompt:
        return False, "system_prompt_changed"
    if list(cand_agent.tools) != list(prev_agent.tools):
        return False, "tools_changed"
    if cand_agent.output_contract != prev_agent.output_contract:
        return False, "output_contract_changed"
    if cand_agent.retrieval == prev_agent.retrieval:
        return True, "identical_agent_behavior"

    prev_r = prev_agent.retrieval
    cand_r = cand_agent.retrieval
    if cand_r.chunk_size != prev_r.chunk_size or cand_r.chunk_overlap != prev_r.chunk_overlap:
        return False, "chunking_changed"
    if cand_r.query_rewrite or prev_r.query_rewrite:
        return False, "query_rewrite_active"
    if rag_index is None:
        return False, "missing_rag_index_for_retrieval_proof"

    new_hits = rag_index.retrieve(
        case.question,
        top_k=cand_r.top_k,
        score_threshold=cand_r.score_threshold,
    )
    new_chunk_ids = [str(h.chunk.metadata.get("chunk_id", "")) for h in new_hits]
    if new_chunk_ids == list(prev_result.retrieved_chunk_ids):
        return True, "identical_retrieved_chunks"
    return False, "retrieved_chunks_changed"


class HoldoutLeakageError(RuntimeError):
    """Raised if any held-out case id or question text leaks into optimizer/fixer prompts."""


def assert_no_holdout_leakage(
    prompts: list[str],
    holdout_cases: list[EvalCase],
) -> None:
    """Assert that zero holdout case IDs or questions appear inside optimizer/fixer prompts."""
    if not prompts or not holdout_cases:
        return
    for prompt_idx, raw_prompt in enumerate(prompts):
        norm_prompt = " ".join(raw_prompt.lower().split())
        for hc in holdout_cases:
            id_pat = re.compile(rf"\b{re.escape(hc.id)}\b", flags=re.IGNORECASE)
            if hc.id and id_pat.search(raw_prompt):
                raise HoldoutLeakageError(
                    f"Holdout leakage detected: holdout case ID '{hc.id}' appeared in optimizer prompt #{prompt_idx}."
                )
            norm_q = " ".join(hc.question.lower().split())
            if len(norm_q) >= 12 and norm_q in norm_prompt:
                raise HoldoutLeakageError(
                    f"Holdout leakage detected: holdout question '{hc.id}' appeared in optimizer prompt #{prompt_idx}."
                )


def classify_failure(
    case: EvalCase,
    result: CaseResult,
    *,
    llm_client: LLMClient | None = None,
    forbidden_cases: list[EvalCase] | None = None,
) -> FailureCategory | None:
    """Classify a failing CaseResult into a diagnostic category (rule-based first, LLM tie-break)."""
    if forbidden_cases:
        assert_no_holdout_leakage(
            [case.id, case.question, result.answer, result.judge_notes],
            forbidden_cases,
        )
    if result.scores.correct and result.scores.grounded and result.scores.refusal_ok:
        return None

    notes_low = result.judge_notes.lower()
    if "violated output contract" in notes_low:
        return "contract_violation"

    if not result.scores.refusal_ok:
        return "wrong_refusal"

    if any(
        tc.get("blocked") or '"ok": false' in str(tc.get("output", "")).lower()
        for tc in result.tool_calls
    ) and not result.scores.correct:
        return "tool_error"

    retrieved_set = set(result.retrieved_chunk_ids)
    retrieved_sources = {cid.split("#", 1)[0] for cid in retrieved_set if "#" in cid}

    # Check chunk-level retrieval miss
    chunk_missed = False
    if case.source_chunk_refs:
        missing_refs = [r for r in case.source_chunk_refs if r not in retrieved_set]
        if len(case.source_chunk_refs) > 1:
            # Cross-doc or multi-chunk case needs all distinct source chunks
            chunk_missed = len(missing_refs) > 0
        else:
            chunk_missed = len(missing_refs) == len(case.source_chunk_refs)
    elif case.expected_sources:
        chunk_missed = not all(src in retrieved_sources for src in case.expected_sources)

    if chunk_missed and not result.scores.correct:
        return "retrieval_miss"

    if not result.scores.grounded:
        return "hallucination"

    if not result.scores.correct:
        return "prompt_defect"

    if llm_client is not None:
        prompt = load_prompt(
            "failure_classifier",
            question=case.question,
            answer=result.answer,
            expected_facts=case.expected_facts,
            expected_sources=case.expected_sources,
            retrieved_chunk_ids=result.retrieved_chunk_ids,
            scores_json=result.scores.model_dump_json(),
            judge_notes=result.judge_notes,
        )
        assert_no_holdout_leakage([prompt], forbidden_cases)
        verdict = llm_client.generate_structured(
            prompt, _FailureClassification, role="generator", temperature=0.0
        )
        return verdict.category
    return "prompt_defect"


def classify_failures(
    cases: list[EvalCase],
    summary: EvalSummary,
    *,
    llm_client: LLMClient | None = None,
    forbidden_cases: list[EvalCase] | None = None,
) -> EvalSummary:
    """Attach `failure_category` to every failing CaseResult inside EvalSummary."""
    case_map = {c.id: c for c in cases}
    updated_results: list[CaseResult] = []
    for res in summary.results:
        case = case_map.get(res.case_id)
        if case is None:
            updated_results.append(res)
            continue
        cat = classify_failure(
            case, res, llm_client=llm_client, forbidden_cases=forbidden_cases
        )
        updated_results.append(res.model_copy(update={"failure_category": cat}))
    return summary.model_copy(update={"results": updated_results})


def _format_failure_summary(
    cases_by_id: dict[str, EvalCase], failing_results: list[CaseResult]
) -> str:
    lines: list[str] = []
    for res in failing_results[:6]:
        c = cases_by_id.get(res.case_id)
        q = c.question if c else res.case_id
        facts = c.expected_facts if c else []
        lines.append(
            f"- [{res.case_id}] Q: {q} | expected_facts={facts} | "
            f"refused={res.refused} | answer={res.answer[:160]} | notes={res.judge_notes[:120]}"
        )
    return "\n".join(lines)


def _pick_top_failure_category(
    failing_results: list[CaseResult],
) -> FailureCategory:
    counts: dict[FailureCategory, int] = {}
    for res in failing_results:
        if res.failure_category is not None:
            counts[res.failure_category] = counts.get(res.failure_category, 0) + 1
    if not counts:
        return "prompt_defect"
    return max(
        counts.keys(),
        key=lambda cat: (
            counts[cat],
            -_CATEGORY_PRIORITY.index(cat),
        ),
    )


def propose_targeted_patch(
    *,
    agent: AgentDefinition,
    requirements: Requirements,
    cases: list[EvalCase],
    results: list[CaseResult],
    llm_client: LLMClient,
    tried_signatures: set[str],
    forbidden_cases: list[EvalCase] | None = None,
    rejected_memory: Sequence[RejectedPatchRecord] = (),
    repeat_warning: str = "",
) -> tuple[AgentDefinition, StructuredPatch]:
    """Generate ONE targeted patch addressing the largest failure category."""
    failing = [r for r in results if r.failure_category is not None]
    cases_by_id = {c.id: c for c in cases}
    top_cat = _pick_top_failure_category(failing)
    cat_results = [r for r in failing if r.failure_category == top_cat] or failing
    failure_summary = _format_failure_summary(cases_by_id, cat_results)
    sections = extract_prompt_sections(agent.system_prompt)
    rejected_txt = format_rejected_patches_prompt(rejected_memory)
    warn_line = f"\nIMPORTANT RETRY NOTICE: {repeat_warning.strip()}\n" if repeat_warning.strip() else ""

    # 1. RETRIEVAL MISS FIXER
    if top_cat == "retrieval_miss":
        ret = agent.retrieval
        next_ret: RetrievalConfig | None = None
        patch_target = ""
        before_val = ""
        after_val = ""
        rationale = ""
        effect = ""

        sig_val = ""
        if ret.top_k < 8 and f"top_k:{ret.top_k}" not in tried_signatures:
            new_k = min(10, ret.top_k + 3)
            next_ret = ret.model_copy(update={"top_k": new_k})
            patch_target = "retrieval.top_k"
            before_val = f"top_k={ret.top_k}"
            after_val = f"top_k={new_k}"
            sig_val = f"top_k:{ret.top_k}"
            rationale = f"Retrieval missed expected chunk(s) in {len(cat_results)} case(s) at top_k={ret.top_k}."
            effect = f"Increase retrieval candidate coverage from {ret.top_k} to {new_k} chunks."
        elif ret.score_threshold > 0.28 and f"thresh:{ret.score_threshold:.2f}" not in tried_signatures:
            new_th = max(0.25, round(ret.score_threshold - 0.15, 2))
            next_ret = ret.model_copy(update={"score_threshold": new_th})
            patch_target = "retrieval.score_threshold"
            before_val = f"score_threshold={ret.score_threshold:.2f}"
            after_val = f"score_threshold={new_th:.2f}"
            sig_val = f"thresh:{ret.score_threshold:.2f}"
            rationale = f"High score_threshold={ret.score_threshold:.2f} filtered relevant chunks."
            effect = f"Lower similarity cutoff to {new_th:.2f} to recover borderline chunks."
        elif not ret.query_rewrite and "query_rewrite:True" not in tried_signatures:
            next_ret = ret.model_copy(update={"query_rewrite": True})
            patch_target = "retrieval.query_rewrite"
            before_val = "query_rewrite=False"
            after_val = "query_rewrite=True"
            sig_val = "query_rewrite:True"
            rationale = "Top-k and threshold adjustments insufficient; enable keyword query rewrite."
            effect = "Expand phrasing mismatches via secondary keyword-focused retrieval."
        elif f"chunk_size:{ret.chunk_size}" not in tried_signatures:
            new_cs = min(1000, ret.chunk_size + 200) if ret.chunk_size < 600 else max(300, ret.chunk_size - 150)
            new_ov = min(ret.chunk_overlap + 20, new_cs // 4)
            next_ret = ret.model_copy(update={"chunk_size": new_cs, "chunk_overlap": new_ov})
            patch_target = "retrieval.chunk_size"
            before_val = f"chunk_size={ret.chunk_size}, chunk_overlap={ret.chunk_overlap}"
            after_val = f"chunk_size={new_cs}, chunk_overlap={new_ov}"
            sig_val = f"chunk_size:{ret.chunk_size}"
            rationale = "Chunk boundaries may split target facts across chunks."
            effect = "Rebuild index with adjusted chunk granularity and overlap."

        if next_ret is not None:
            patch = StructuredPatch(
                type="retrieval",
                target=patch_target,
                before=before_val,
                after=after_val,
                rationale=rationale,
                expected_effect=effect,
                signature=sig_val,
            )
            candidate = agent.model_copy(update={"retrieval": next_ret})
            return candidate, patch
        # Fall back to prompt refinement if all retrieval levers exhausted
        top_cat = "prompt_defect"

    # 2. HALLUCINATION FIXER
    if top_cat == "hallucination":
        target_sec = "## Grounding and Citations"
        cur_body = sections.get(
            target_sec,
            f"Answer ONLY from retrieved context and cite sources using `{agent.output_contract.citation_format}`.",
        )
        prompt = load_prompt(
            "fix_grounding",
            current_section_body=cur_body,
            citation_format=agent.output_contract.citation_format,
            refusal_format=agent.output_contract.refusal_format,
            failure_summary=failure_summary,
            rejected_patches=rejected_txt,
            repeat_warning=warn_line,
        )
        if forbidden_cases:
            assert_no_holdout_leakage([prompt], forbidden_cases)
        out = llm_client.generate_structured(
            prompt, _GroundingPatchOutput, role="generator", temperature=0.0
        )
        new_body = out.patched_body.strip()
        # Preserve mandatory grounding keywords deterministically
        if "retrieved" not in new_body.lower():
            new_body = f"Answer ONLY using facts present in retrieved context.\n{new_body}"
        if "cite" not in new_body.lower():
            new_body = f"{new_body}\nCite sources using `{agent.output_contract.citation_format}`."
        patched_prompt = _replace_one_section(agent.system_prompt, target_sec, new_body)
        patch = StructuredPatch(
            type="prompt_grounding",
            target=target_sec,
            before=cur_body,
            after=new_body,
            rationale=out.rationale,
            expected_effect=out.expected_effect,
        )
        return agent.model_copy(update={"system_prompt": patched_prompt}), patch

    # 3. WRONG REFUSAL FIXER
    if top_cat == "wrong_refusal":
        target_sec = "## Refusal Policy"
        cur_body = sections.get(
            target_sec,
            f"Refuse unsupported queries using `{agent.output_contract.refusal_format}`.",
        )
        over_count = sum(
            1
            for r in cat_results
            if not cases_by_id[r.case_id].should_refuse and r.refused
        )
        direction = "over_refusal" if over_count >= (len(cat_results) / 2) else "under_refusal"
        prompt = load_prompt(
            "fix_refusal",
            refusal_direction=direction,
            current_section_body=cur_body,
            must_refuse_list=requirements.must_refuse,
            refusal_format=agent.output_contract.refusal_format,
            failure_summary=failure_summary,
            rejected_patches=rejected_txt,
            repeat_warning=warn_line,
        )
        if forbidden_cases:
            assert_no_holdout_leakage([prompt], forbidden_cases)
        out = llm_client.generate_structured(
            prompt, _RefusalPatchOutput, role="generator", temperature=0.0
        )
        new_body = out.patched_body.strip()
        if agent.output_contract.refusal_format not in new_body:
            new_body = f"Refusal format: `{agent.output_contract.refusal_format}`\n{new_body}"
        for mr in requirements.must_refuse:
            if mr not in new_body:
                new_body = f"{new_body}\n- {mr}"
        patched_prompt = _replace_one_section(agent.system_prompt, target_sec, new_body)
        patch = StructuredPatch(
            type="prompt_refusal",
            target=target_sec,
            before=cur_body,
            after=new_body,
            rationale=out.rationale,
            expected_effect=out.expected_effect,
        )
        return agent.model_copy(update={"system_prompt": patched_prompt}), patch

    # 4. PROMPT DEFECT / CONTRACT VIOLATION / TOOL ERROR FIXER
    if top_cat == "tool_error" and "## Tool Usage Policy" in sections:
        target_sec = "## Tool Usage Policy"
    else:
        target_sec = (
            "## Role and Scope"
            if "## Role and Scope" in sections
            else next(iter(sections.keys()), "## Role and Scope")
        )
    cur_body = sections.get(target_sec, agent.system_prompt)
    editable_sections = [
        k
        for k in sections.keys()
        if k in {"## Role and Scope", "## Handling Ambiguity", "## Tool Usage Policy"}
    ] or [target_sec]
    prompt = load_prompt(
        "fix_prompt_patch",
        target_section=target_sec,
        current_section_body=cur_body,
        failure_summary=failure_summary,
        candidate_sections=", ".join(editable_sections),
        rejected_patches=rejected_txt,
        repeat_warning=warn_line,
    )
    if forbidden_cases:
        assert_no_holdout_leakage([prompt], forbidden_cases)
    out = llm_client.generate_structured(
        prompt, _SectionPatchOutput, role="generator", temperature=0.0
    )
    chosen_sec = (
        out.target_section.strip()
        if out.target_section.strip() in editable_sections
        else target_sec
    )
    before_chosen = sections.get(chosen_sec, cur_body)
    patched_prompt = _replace_one_section(
        agent.system_prompt, chosen_sec, out.patched_body
    )
    patch = StructuredPatch(
        type="prompt_section",
        target=chosen_sec,
        before=before_chosen,
        after=out.patched_body.strip(),
        rationale=out.rationale,
        expected_effect=out.expected_effect,
    )
    return agent.model_copy(update={"system_prompt": patched_prompt}), patch


def propose_non_repeating_patch(
    *,
    agent: AgentDefinition,
    requirements: Requirements,
    cases: list[EvalCase],
    results: list[CaseResult],
    llm_client: LLMClient,
    tried_signatures: set[str],
    rejected_memory: Sequence[RejectedPatchRecord],
    forbidden_cases: list[EvalCase] | None = None,
    repeat_threshold: float | None = None,
    propose_fn: Callable[..., tuple[AgentDefinition, StructuredPatch]] = propose_targeted_patch,
) -> tuple[AgentDefinition | None, StructuredPatch, bool, bool]:
    """Propose a patch, retrying once if it repeats `rejected_memory`.

    Returns `(candidate_base_or_None, patch, repeat_detected, stopped_as_repeat)`.
    """
    eff_thresh = (
        float(repeat_threshold)
        if repeat_threshold is not None
        else float(getattr(llm_client.config, "repeat_patch_threshold", 0.90))
    )
    cand_base, patch = propose_fn(
        agent=agent,
        requirements=requirements,
        cases=cases,
        results=results,
        llm_client=llm_client,
        tried_signatures=tried_signatures,
        forbidden_cases=forbidden_cases,
        rejected_memory=rejected_memory,
        repeat_warning="",
    )
    matched = is_repeat_patch(patch, rejected_memory, threshold=eff_thresh)
    if matched is None:
        return cand_base, patch, False, False

    retry_msg = (
        f"Previous attempt repeated rejected iter {matched.iteration} patch on "
        f"{matched.target} (diff={matched.normalized_diff[:120]!r}). You MUST propose a "
        "materially different mechanism, wording, section, or parameter."
    )
    llm_client._check_budget()
    cand_retry, patch_retry = propose_fn(
        agent=agent,
        requirements=requirements,
        cases=cases,
        results=results,
        llm_client=llm_client,
        tried_signatures=tried_signatures,
        forbidden_cases=forbidden_cases,
        rejected_memory=rejected_memory,
        repeat_warning=retry_msg,
    )
    if is_repeat_patch(patch_retry, rejected_memory, threshold=eff_thresh) is not None:
        return None, patch_retry, True, True
    return cand_retry, patch_retry, True, False


def _compute_bucket_deltas(
    before: EvalSummary, after: EvalSummary
) -> dict[str, float]:
    buckets = sorted(set(before.bucket_scores.keys()) | set(after.bucket_scores.keys()))
    deltas: dict[str, float] = {}
    for b in buckets:
        b_score = before.bucket_scores[b].mean_score if b in before.bucket_scores else 0.0
        a_score = after.bucket_scores[b].mean_score if b in after.bucket_scores else 0.0
        deltas[b] = round(a_score - b_score, 4)
    return deltas


def run_optimizer_loop(
    *,
    initial_agent: AgentDefinition,
    requirements: Requirements,
    cases: list[EvalCase],
    rag_index: RAGIndex,
    docs_dir: Path | str,
    llm_client: LLMClient,
    baseline_summary: EvalSummary | None = None,
    eval_fn: Callable[[AgentDefinition, RAGIndex], EvalSummary] | None = None,
    max_iterations: int = HARD_MAX_ITERATIONS,
    regression_tolerance: float = 0.05,
    on_iteration_complete: Callable[[int, AgentDefinition, EvalSummary, IterationLog], None] | None = None,
    forbidden_cases: list[EvalCase] | None = None,
) -> OptimizationResult:
    """Run targeted critic-optimizer iterations with regression guard, rollback, and early stop."""
    capped_iters = min(max(0, max_iterations), HARD_MAX_ITERATIONS)

    def _default_eval(agent: AgentDefinition, active_idx: RAGIndex) -> EvalSummary:
        pairs = []
        for case in cases:
            resp = run_agent(
                agent,
                case.question,
                rag_index=active_idx,
                docs_dir=docs_dir,
                llm_client=llm_client,
                config=llm_client.config,
            )
            pairs.append((case, resp))
        summary = evaluate_cases(pairs, llm_client=llm_client)
        return classify_failures(
            cases, summary, llm_client=llm_client, forbidden_cases=forbidden_cases
        )

    evaluator = eval_fn or _default_eval

    current_index = rag_index
    current_agent = initial_agent
    raw_baseline = baseline_summary or evaluator(current_agent, current_index)
    classified_baseline = classify_failures(
        cases, raw_baseline, llm_client=llm_client, forbidden_cases=forbidden_cases
    )
    current_summary = classified_baseline

    agent_versions: list[AgentDefinition] = [current_agent]
    results_by_iteration: dict[int, list[CaseResult]] = {0: list(current_summary.results)}
    logs: list[IterationLog] = []
    rejected_memory: list[RejectedPatchRecord] = []
    repeat_detected_count = 0
    tried_signatures: set[str] = set()
    consecutive_non_improving = 0
    stop_reason = "Completed configured optimization budget."

    if capped_iters == 0:
        stop_reason = "Optimization skipped (max_iterations=0)."

    for iteration in range(1, capped_iters + 1):
        failing = [r for r in current_summary.results if r.failure_category is not None]
        if not failing:
            stop_reason = "Zero failures remaining."
            break
        if consecutive_non_improving >= 2:
            stop_reason = "Early stop after 2 consecutive non-improving iterations."
            break

        calls_before = llm_client.usage.llm_calls
        tokens_before = llm_client.usage.total_tokens

        try:
            llm_client._check_budget()
            cand_opt, patch, repeat_detected, stopped_repeat = propose_non_repeating_patch(
                agent=current_agent,
                requirements=requirements,
                cases=cases,
                results=current_summary.results,
                llm_client=llm_client,
                tried_signatures=tried_signatures,
                rejected_memory=rejected_memory,
                forbidden_cases=forbidden_cases,
            )
        except BudgetExceededError as exc:
            stop_reason = f"Budget exhausted before iteration {iteration}: {exc}"
            break

        if repeat_detected:
            repeat_detected_count += 1
        if stopped_repeat or cand_opt is None:
            stop_reason = "no_new_patch_candidate"
            break
        candidate_base = cand_opt

        sig = patch.signature or f"{patch.target}:{patch.before[:40]}"
        tried_signatures.add(sig)
        top_cat_addressed = _pick_top_failure_category(failing)
        failures_addressed = sorted({r.case_id for r in failing})

        candidate_agent = candidate_base.model_copy(
            update={
                "version": f"v{iteration}",
                "provenance": current_agent.provenance.model_copy(
                    update={
                        "changed_by_iteration": iteration,
                        "notes": list(current_agent.provenance.notes)
                        + [f"iter-{iteration} ({patch.type}): {patch.rationale}"],
                    }
                ),
            }
        )

        # Safety invariant guard BEFORE evaluating candidate
        invariant_issues = check_prompt_invariants(
            candidate_agent.system_prompt,
            requirements=requirements,
            refusal_format=candidate_agent.output_contract.refusal_format,
            baseline_prompt=current_agent.system_prompt,
        )
        if invariant_issues:
            reason = (
                f"{patch.rationale} | ROLLED BACK: safety invariant violated ({'; '.join(invariant_issues)})."
            )
            log_entry = IterationLog(
                iteration=iteration,
                change=IterationChange(
                    type=patch.type,
                    target=patch.target,
                    diff=f"{patch.before} -> {patch.after}",
                ),
                reason=reason,
                failures_addressed=failures_addressed,
                score_before=current_summary.overall_score,
                score_after=current_summary.overall_score,
                bucket_deltas={b: 0.0 for b in current_summary.bucket_scores},
                rolled_back=True,
                repeat_detected=repeat_detected,
                cost={
                    "calls": llm_client.usage.llm_calls - calls_before,
                    "tokens": llm_client.usage.total_tokens - tokens_before,
                },
            )
            logs.append(log_entry)
            rejected_memory.append(
                make_rejected_patch_record(
                    iteration=iteration,
                    category=top_cat_addressed,
                    patch=patch,
                    failures_addressed=failures_addressed,
                )
            )
            consecutive_non_improving += 1
            if on_iteration_complete:
                on_iteration_complete(iteration, current_agent, current_summary, log_entry)
            continue

        # Rebuild RAG index only if chunking parameters changed
        candidate_index = current_index
        if (
            candidate_agent.retrieval.chunk_size != current_agent.retrieval.chunk_size
            or candidate_agent.retrieval.chunk_overlap != current_agent.retrieval.chunk_overlap
        ):
            candidate_index = RAGIndex.from_directory(
                docs_dir,
                embeddings=llm_client,
                chunk_size=candidate_agent.retrieval.chunk_size,
                chunk_overlap=candidate_agent.retrieval.chunk_overlap,
            )

        try:
            raw_candidate_sum = evaluator(candidate_agent, candidate_index)
            candidate_sum = classify_failures(
                cases,
                raw_candidate_sum,
                llm_client=llm_client,
                forbidden_cases=forbidden_cases,
            )
        except BudgetExceededError as exc:
            stop_reason = f"Budget exhausted during iteration {iteration} evaluation: {exc}"
            break

        score_before = current_summary.overall_score
        score_after = candidate_sum.overall_score
        bucket_deltas = _compute_bucket_deltas(current_summary, candidate_sum)

        regressed_buckets = [
            b
            for b, delta in bucket_deltas.items()
            if b in current_summary.bucket_scores and delta < -regression_tolerance
        ]
        overall_dropped = score_after < score_before - 1e-6
        rolled_back = overall_dropped or bool(regressed_buckets)

        reason = patch.rationale
        if regressed_buckets:
            reason += f" | ROLLED BACK: bucket regression beyond tolerance in {regressed_buckets}."
        elif overall_dropped:
            reason += f" | ROLLED BACK: overall score dropped ({score_before:.4f} -> {score_after:.4f})."

        log_entry = IterationLog(
            iteration=iteration,
            change=IterationChange(
                type=patch.type,
                target=patch.target,
                diff=f"{patch.before[:140]} -> {patch.after[:140]}",
            ),
            reason=reason,
            failures_addressed=failures_addressed,
            score_before=score_before,
            score_after=score_after,
            bucket_deltas=bucket_deltas,
            rolled_back=rolled_back,
            repeat_detected=repeat_detected,
            cost={
                "calls": llm_client.usage.llm_calls - calls_before,
                "tokens": llm_client.usage.total_tokens - tokens_before,
            },
        )
        logs.append(log_entry)
        results_by_iteration[iteration] = list(candidate_sum.results)

        if rolled_back:
            consecutive_non_improving += 1
            rejected_memory.append(
                make_rejected_patch_record(
                    iteration=iteration,
                    category=top_cat_addressed,
                    patch=patch,
                    failures_addressed=failures_addressed,
                )
            )
        else:
            improved = (
                score_after > score_before + 1e-6
                or candidate_sum.pass_rate > current_summary.pass_rate + 1e-6
            )
            consecutive_non_improving = 0 if improved else (consecutive_non_improving + 1)
            current_agent = candidate_agent
            current_summary = candidate_sum
            current_index = candidate_index
            agent_versions.append(candidate_agent)

        if on_iteration_complete:
            on_iteration_complete(iteration, current_agent, current_summary, log_entry)
    else:
        if consecutive_non_improving >= 2:
            stop_reason = "Early stop after 2 consecutive non-improving iterations."
        elif all(r.failure_category is None for r in current_summary.results):
            stop_reason = "Zero failures remaining."
        else:
            stop_reason = f"Reached iteration limit ({capped_iters})."

    return OptimizationResult(
        final_agent=current_agent,
        final_summary=current_summary,
        baseline_summary=classified_baseline,
        agent_versions=agent_versions,
        results_by_iteration=results_by_iteration,
        logs=logs,
        rejected_patch_memory=rejected_memory,
        repeat_detected_count=repeat_detected_count,
        stop_reason=stop_reason,
    )
