"""Phase 5 evaluation generator with multi-stage validation and drop logging."""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from forgeai.llm import LLMClient, load_prompt, run_bounded
from forgeai.rag import RAGIndex
from forgeai.schemas import EvalCase, EvalSplitInfo, EvalValidation, Requirements
from forgeai.stages.intake import format_inventory_summary
from forgeai.rag import DocInventory, FileInventoryItem

logger = logging.getLogger(__name__)

DEFAULT_TARGETS: dict[str, int] = {
    "answerable": 12,
    "out_of_scope": 5,
    "edge": 4,
}

DEFAULT_MINIMUMS: dict[str, int] = {
    "answerable": 12,
    "out_of_scope": 5,
    "edge": 3,
}

_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "that",
    "this",
    "it",
    "as",
}

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
}


MIN_EVALS_FOR_HOLDOUT = 8


class EvalSplitResult(BaseModel):
    """Stratified dev/holdout split of validated EvalCases."""

    dev_cases: list[EvalCase] = Field(default_factory=list)
    holdout_cases: list[EvalCase] = Field(default_factory=list)
    split_info: EvalSplitInfo


def split_eval_set(
    evals: list[EvalCase],
    *,
    holdout_frac: float = 0.25,
    seed: int = 42,
    no_holdout: bool = False,
    min_total_for_split: int = MIN_EVALS_FOR_HOLDOUT,
) -> EvalSplitResult:
    """Deterministically split `evals` into stratified dev/holdout subsets."""
    ordered = list(evals)
    warnings: list[str] = []

    if no_holdout or holdout_frac <= 0.0:
        warnings.append(
            f"HOLDOUT DISABLED (--no-holdout): all {len(ordered)} eval case(s) used in dev; "
            "final score has zero held-out verification and may reflect eval-set fitting."
        )
        return EvalSplitResult(
            dev_cases=ordered,
            holdout_cases=[],
            split_info=EvalSplitInfo(
                seed=seed,
                holdout_frac=max(0.0, float(holdout_frac)),
                no_holdout=True,
                tiny_fallback=False,
                dev_ids=[c.id for c in ordered],
                holdout_ids=[],
                warnings=warnings,
            ),
        )

    if len(ordered) < min_total_for_split:
        warnings.append(
            f"TINY EVAL SET WARNING: only {len(ordered)} validated case(s) (< {min_total_for_split}); "
            "automatically disabled holdout split (--no-holdout equivalent) so dev optimization retains coverage."
        )
        return EvalSplitResult(
            dev_cases=ordered,
            holdout_cases=[],
            split_info=EvalSplitInfo(
                seed=seed,
                holdout_frac=float(holdout_frac),
                no_holdout=True,
                tiny_fallback=True,
                dev_ids=[c.id for c in ordered],
                holdout_ids=[],
                warnings=warnings,
            ),
        )

    rng = random.Random(seed)
    has_hard_tier = any(c.subtype == "hard" for c in ordered)
    by_bucket: dict[str, list[EvalCase]] = {}
    for c in sorted(ordered, key=lambda x: x.id):
        key = (
            f"{c.category}:{'hard' if c.subtype == 'hard' else 'base'}"
            if has_hard_tier
            else c.category
        )
        by_bucket.setdefault(key, []).append(c)

    holdout_ids: set[str] = set()
    for bucket in sorted(by_bucket.keys()):
        bucket_cases = list(by_bucket[bucket])
        rng.shuffle(bucket_cases)
        n = len(bucket_cases)
        if n >= 3:
            k = max(1, min(n - 1, round(n * holdout_frac)))
        else:
            k = 0
        for chosen in bucket_cases[:k]:
            holdout_ids.add(chosen.id)

    if not holdout_ids and len(ordered) >= 2:
        pool = sorted(ordered, key=lambda x: x.id)
        rng.shuffle(pool)
        k_total = max(1, min(len(pool) - 1, round(len(pool) * holdout_frac)))
        holdout_ids = {c.id for c in pool[:k_total]}

    dev_cases = [c for c in ordered if c.id not in holdout_ids]
    holdout_cases = [c for c in ordered if c.id in holdout_ids]
    return EvalSplitResult(
        dev_cases=dev_cases,
        holdout_cases=holdout_cases,
        split_info=EvalSplitInfo(
            seed=seed,
            holdout_frac=float(holdout_frac),
            no_holdout=False,
            tiny_fallback=False,
            dev_ids=[c.id for c in dev_cases],
            holdout_ids=[c.id for c in holdout_cases],
            warnings=warnings,
        ),
    )


class EvalShortfallError(RuntimeError):
    """Raised when strict_minimums=True and bucket minimums cannot be met after regen rounds."""


class _CandidateEval(BaseModel):
    question: str = Field(..., min_length=5)
    expected_facts: list[str] = Field(default_factory=list)
    source_chunk_refs: list[str] = Field(default_factory=list)
    subtype: str = Field(default="standard", min_length=1)


class _CandidateEvalList(BaseModel):
    candidates: list[_CandidateEval] = Field(default_factory=list)


class _AnswerabilityCheck(BaseModel):
    answerable: bool
    reason: str = Field(..., min_length=1)


class BucketDropStats(BaseModel):
    """Per-bucket accounting of generated, kept, and dropped eval candidates."""

    generated: int = 0
    kept: int = 0
    dropped: int = 0
    regen_rounds_used: int = 0
    drop_reasons: dict[str, int] = Field(default_factory=dict)
    dropped_details: list[dict[str, str]] = Field(default_factory=list)


class EvalDropLog(BaseModel):
    """Complete drop log and shortfall warnings persisted to evalgen_drop_log.json."""

    buckets: dict[str, BucketDropStats] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    total_generated: int = 0
    total_kept: int = 0
    total_dropped: int = 0


class EvalGenerationResult(BaseModel):
    """Return payload from generate_evals containing cases, drop log, and warnings."""

    cases: list[EvalCase]
    drop_log: EvalDropLog
    warnings: list[str] = Field(default_factory=list)


def normalize_text_for_match(text: str) -> str:
    """Lowercase, normalize commas inside numbers, strip punctuation, collapse spaces."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    cleaned = re.sub(r"[^\w\s./%-]", " ", cleaned)
    return " ".join(cleaned.split())


def extract_numbers(text: str) -> list[float]:
    """Extract numeric values from digits and common English number words."""
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    values: list[float] = []
    for match in re.finditer(r"(?<![a-zA-Z0-9.])\d+(?:\.\d+)?(?![a-zA-Z0-9.])", normalized):
        try:
            values.append(float(match.group(0)))
        except ValueError:
            continue
    # Also extract numbers embedded inside codes like OPT-101 or 240V
    for match in re.finditer(r"\d+(?:\.\d+)?", normalized):
        try:
            val = float(match.group(0))
            if val not in values:
                values.append(val)
        except ValueError:
            continue
    tokens = re.findall(r"[a-z]+", normalized)
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _NUMBER_WORDS:
            val = _NUMBER_WORDS[tok]
            if val < 100 and idx + 1 < len(tokens) and tokens[idx + 1] in {"hundred", "thousand"}:
                mult = _NUMBER_WORDS[tokens[idx + 1]]
                values.append(float(val * mult))
                idx += 2
                continue
            if (
                val >= 20
                and val < 100
                and idx + 1 < len(tokens)
                and tokens[idx + 1] in _NUMBER_WORDS
                and _NUMBER_WORDS[tokens[idx + 1]] < 10
            ):
                val += _NUMBER_WORDS[tokens[idx + 1]]
                idx += 1
            values.append(float(val))
        idx += 1
    return values


def _canonicalize_number_words(text: str) -> str:
    """Replace standalone English number words (e.g. 'thirty', 'one hundred') with digits."""
    tokens = text.split()
    out: list[str] = []
    idx = 0
    while idx < len(tokens):
        raw_tok = tokens[idx]
        low = raw_tok.strip(".,;:!?\"'()[]").lower()
        if low in _NUMBER_WORDS:
            val = _NUMBER_WORDS[low]
            if (
                val < 100
                and idx + 1 < len(tokens)
                and tokens[idx + 1].strip(".,;:!?\"'()[]").lower() in {"hundred", "thousand"}
            ):
                mult = _NUMBER_WORDS[tokens[idx + 1].strip(".,;:!?\"'()[]").lower()]
                out.append(str(val * mult))
                idx += 2
                continue
            if (
                20 <= val < 100
                and idx + 1 < len(tokens)
                and tokens[idx + 1].strip(".,;:!?\"'()[]").lower() in _NUMBER_WORDS
                and _NUMBER_WORDS[tokens[idx + 1].strip(".,;:!?\"'()[]").lower()] < 10
            ):
                val += _NUMBER_WORDS[tokens[idx + 1].strip(".,;:!?\"'()[]").lower()]
                out.append(str(val))
                idx += 2
                continue
            out.append(str(val))
            idx += 1
            continue
        out.append(raw_tok)
        idx += 1
    return " ".join(out)


def fact_in_chunk(
    fact: str,
    chunk_text: str,
    *,
    fuzzy_threshold: float = 82.0,
) -> tuple[bool, str]:
    """Verify an expected fact is literally or closely supported in `chunk_text` with exact numbers."""
    norm_fact = normalize_text_for_match(_canonicalize_number_words(fact))
    norm_chunk = normalize_text_for_match(_canonicalize_number_words(chunk_text))
    if not norm_fact or not norm_chunk:
        return False, "empty_fact_or_chunk"

    fact_nums = extract_numbers(fact)
    chunk_nums = extract_numbers(chunk_text)
    for num in fact_nums:
        if not any(abs(num - c_num) <= 1e-6 for c_num in chunk_nums):
            return False, f"number_mismatch:{num:g}"

    if norm_fact in norm_chunk:
        return True, "exact_substring"

    # Token coverage defense against partial_ratio passing fabricated nouns/adjectives
    fact_tokens = [
        t for t in re.findall(r"[a-z0-9]+", norm_fact) if t not in _STOPWORDS and len(t) >= 2
    ]
    chunk_tokens = set(re.findall(r"[a-z0-9]+", norm_chunk))
    if fact_tokens:
        matched_tokens = 0
        for ft in fact_tokens:
            if ft in chunk_tokens or any(
                fuzz.ratio(ft, ct) >= 88.0 for ct in chunk_tokens
            ):
                matched_tokens += 1
        recall = matched_tokens / len(fact_tokens)
        if recall < 0.80:
            return False, f"low_token_recall:{recall:.2f}"

    score = fuzz.partial_ratio(norm_fact, norm_chunk)
    if score >= fuzzy_threshold:
        return True, f"fuzzy_match:{score:.1f}"
    return False, f"low_fuzzy_score:{score:.1f}"


def _code_and_number_signature(text: str) -> tuple[tuple[float, ...], tuple[str, ...]]:
    nums = tuple(sorted(extract_numbers(text)))
    codes = tuple(
        sorted(set(re.findall(r"\b[a-zA-Z]{1,6}[-_]\d+[a-zA-Z0-9-]*\b", text.lower())))
    )
    return nums, codes


def is_duplicate_question(
    question: str,
    existing_questions: list[str],
    *,
    sort_threshold: float = 80.0,
    set_threshold: float = 88.0,
) -> bool:
    """Detect exact, embedded compound, or paraphrased duplicate questions while preserving numeric variants."""
    low_q = " ".join(question.lower().split())
    norm_q = normalize_text_for_match(question)
    if not norm_q:
        return True
    q_sig = _code_and_number_signature(question)
    for existing in existing_questions:
        low_e = " ".join(existing.lower().split())
        if len(low_q) >= 12 and len(low_e) >= 12 and (low_e in low_q or low_q in low_e):
            return True
        norm_e = normalize_text_for_match(existing)
        if norm_q == norm_e:
            return True
        shorter_norm, longer_norm = (
            (norm_q, norm_e) if len(norm_q) <= len(norm_e) else (norm_e, norm_q)
        )
        if (
            len(shorter_norm) >= 24
            and re.search(rf"\b{re.escape(shorter_norm)}\b", longer_norm) is not None
            and re.search(
                r"(?:,\s*and\s+|;\s+|\band\s+(?:what|how|when|where|which|who)\b)",
                longer_norm,
            )
            is not None
        ):
            return True
        if q_sig != _code_and_number_signature(existing):
            continue
        if fuzz.token_sort_ratio(norm_q, norm_e) >= sort_threshold:
            return True
        if fuzz.token_set_ratio(norm_q, norm_e) >= set_threshold:
            return True
    return False


def _sample_stratified_chunks(
    chunks: list[Document],
    count: int,
    round_idx: int,
) -> list[Document]:
    if not chunks or count <= 0:
        return []
    by_source: dict[str, list[Document]] = {}
    for ch in chunks:
        src = str(ch.metadata.get("source", "unknown"))
        by_source.setdefault(src, []).append(ch)
    sources = sorted(by_source.keys())
    sampled: list[Document] = []
    depth = round_idx
    while len(sampled) < count:
        added_in_pass = False
        for src in sources:
            src_chunks = by_source[src]
            if depth < len(src_chunks):
                sampled.append(src_chunks[depth])
                added_in_pass = True
                if len(sampled) >= count:
                    break
        if not added_in_pass:
            break
        depth += 1
    if not sampled:
        sampled = chunks[:count]
    return sampled


def _sample_crossdoc_pairs(
    chunks: list[Document],
    count: int,
    round_idx: int,
) -> list[tuple[Document, Document]]:
    by_source: dict[str, list[Document]] = {}
    for ch in chunks:
        src = str(ch.metadata.get("source", "unknown"))
        by_source.setdefault(src, []).append(ch)
    sources = sorted(by_source.keys())
    if len(sources) < 2 or count <= 0:
        return []
    pairs: list[tuple[Document, Document]] = []
    n_src = len(sources)
    for idx in range(count):
        s1 = sources[(idx + round_idx) % n_src]
        s2 = sources[(idx + round_idx + 1) % n_src]
        if s1 == s2:
            continue
        c1 = by_source[s1][(idx + round_idx) % len(by_source[s1])]
        c2 = by_source[s2][(idx + round_idx) % len(by_source[s2])]
        pairs.append((c1, c2))
    return pairs


def _format_chunks_for_prompt(chunks: list[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[chunk_id={c.metadata.get('chunk_id')}, source={c.metadata.get('source')}]\n{c.page_content}"
        for c in chunks
    )


def _format_pairs_for_prompt(pairs: list[tuple[Document, Document]]) -> str:
    blocks: list[str] = []
    for idx, (c1, c2) in enumerate(pairs, start=1):
        blocks.append(
            f"Pair {idx}:\n"
            f"  A [chunk_id={c1.metadata.get('chunk_id')}, source={c1.metadata.get('source')}]:\n  {c1.page_content}\n"
            f"  B [chunk_id={c2.metadata.get('chunk_id')}, source={c2.metadata.get('source')}]:\n  {c2.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def _fallback_inventory_summary(rag_index: RAGIndex) -> str:
    by_src: dict[str, list[Document]] = {}
    for c in rag_index.chunks:
        by_src.setdefault(str(c.metadata.get("source", "unknown")), []).append(c)
    lines = [f"Indexed sources ({len(by_src)}):"]
    for src, docs in sorted(by_src.items()):
        preview = " ".join(docs[0].page_content.split())[:180]
        lines.append(f"- {src} (chunks={len(docs)}): preview={preview}")
    return "\n".join(lines)


def _record_drop(
    stats: BucketDropStats,
    question: str,
    reason: str,
) -> None:
    stats.dropped += 1
    category_key = reason.split(":", 1)[0]
    stats.drop_reasons[category_key] = stats.drop_reasons.get(category_key, 0) + 1
    stats.dropped_details.append({"question": question[:180], "reason": reason})


def _check_chunk_answerability(
    *,
    question: str,
    context_text: str,
    llm_client: LLMClient,
) -> _AnswerabilityCheck:
    prompt = load_prompt(
        "evalgen_validator",
        question=question,
        context_text=context_text,
    )
    return llm_client.generate_structured(
        prompt, _AnswerabilityCheck, role="generator", temperature=0.0
    )


def generate_evals(
    *,
    brief: str,
    requirements: Requirements,
    rag_index: RAGIndex,
    llm_client: LLMClient,
    inventory: DocInventory | None = None,
    targets: dict[str, int] | None = None,
    minimums: dict[str, int] | None = None,
    max_regen_rounds: int = 2,
    oos_similarity_threshold: float = 0.78,
    strict_minimums: bool = False,
    hard_evals: bool = False,
    hard_target: int = 5,
    evals_out_path: Path | str | None = None,
    drop_log_out_path: Path | str | None = None,
) -> EvalGenerationResult:
    """Generate and validate stratified evals across answerable, out_of_scope, and edge buckets."""
    active_targets = dict(DEFAULT_TARGETS)
    if targets:
        active_targets.update(targets)
    active_mins = dict(DEFAULT_MINIMUMS)
    if minimums:
        active_mins.update(minimums)

    chunks_by_id: dict[str, Document] = {
        str(c.metadata.get("chunk_id", "")): c
        for c in rag_index.chunks
        if c.metadata.get("chunk_id")
    }
    distinct_sources = sorted(
        {str(c.metadata.get("source", "unknown")) for c in rag_index.chunks}
    )
    inv_summary = (
        format_inventory_summary(inventory)
        if inventory is not None
        else _fallback_inventory_summary(rag_index)
    )
    req_json = requirements.model_dump_json(indent=2)

    kept_cases: list[EvalCase] = []
    kept_questions: list[str] = []
    drop_stats: dict[str, BucketDropStats] = {
        "answerable": BucketDropStats(),
        "out_of_scope": BucketDropStats(),
        "edge": BucketDropStats(),
    }
    warnings: list[str] = []

    def _next_id(category: str, idx: int) -> str:
        prefix = {"answerable": "ans", "out_of_scope": "oos", "edge": "edge"}[category]
        return f"{prefix}-{idx:03d}"

    def _validate_grounded_batch(
        candidates: list[_CandidateEval],
        *,
        category: Literal["answerable", "edge"],
        target: int,
        stats: BucketDropStats,
        require_crossdoc: bool = False,
        subtype_override: str | None = None,
    ) -> None:
        idx = 0
        workers = max(1, llm_client.config.concurrency)
        while stats.kept < target and idx < len(candidates):
            needed = target - stats.kept
            wave: list[tuple[str, _CandidateEval, list[str], list[str], list[str], str]] = []
            seen_in_wave = list(kept_questions)

            while idx < len(candidates) and len(wave) < needed:
                cand = candidates[idx]
                idx += 1
                stats.generated += 1
                q = cand.question.strip()
                if is_duplicate_question(q, seen_in_wave):
                    _record_drop(stats, q, "duplicate_question")
                    continue
                refs = [r.strip() for r in cand.source_chunk_refs if r.strip() in chunks_by_id]
                if not refs:
                    _record_drop(stats, q, "invalid_or_missing_chunk_ref")
                    continue
                ref_chunks = [chunks_by_id[r] for r in refs]
                sources = list(
                    dict.fromkeys(str(ch.metadata.get("source", "unknown")) for ch in ref_chunks)
                )
                need_two_sources = require_crossdoc or (
                    subtype_override == "hard"
                    and cand.subtype.strip().lower().startswith("cross_doc")
                )
                if need_two_sources and len(sources) < 2:
                    _record_drop(stats, q, "crossdoc_needs_two_distinct_sources")
                    continue
                facts = [f.strip() for f in cand.expected_facts if f.strip()]
                if not facts:
                    _record_drop(stats, q, "missing_expected_facts")
                    continue

                combined_chunk_text = "\n\n".join(ch.page_content for ch in ref_chunks)
                bad_fact_reason: str | None = None
                for fact in facts:
                    ok_fact, reason = fact_in_chunk(fact, combined_chunk_text)
                    if not ok_fact:
                        bad_fact_reason = reason
                        break
                if bad_fact_reason is not None:
                    _record_drop(stats, q, f"fact_not_in_chunk:{bad_fact_reason}")
                    continue

                seen_in_wave.append(q)
                wave.append((q, cand, facts, sources, refs, combined_chunk_text))

            if not wave:
                continue

            checks = run_bounded(
                wave,
                lambda item: _check_chunk_answerability(
                    question=item[0], context_text=item[5], llm_client=llm_client
                ),
                max_workers=workers,
            )
            for (q, cand, facts, sources, refs, _ctx), ans_check in zip(wave, checks):
                if stats.kept >= target:
                    break
                if not ans_check.answerable:
                    _record_drop(stats, q, "not_answerable_from_chunk")
                    continue
                case_idx = stats.kept + 1
                kept_cases.append(
                    EvalCase(
                        id=_next_id(category, case_idx),
                        category=category,
                        subtype=subtype_override
                        or cand.subtype.strip()
                        or ("cross_doc" if require_crossdoc else "factual"),
                        question=q,
                        expected_facts=facts,
                        expected_sources=sources,
                        should_refuse=False,
                        source_chunk_refs=refs,
                        validation=EvalValidation(
                            fact_in_chunk_ok=True,
                            scope_ok=True,
                            notes=ans_check.reason[:200],
                        ),
                    )
                )
                kept_questions.append(q)
                stats.kept += 1

    # 1. ANSWERABLE BUCKET
    ans_target = active_targets["answerable"]
    ans_stats = drop_stats["answerable"]
    if ans_target > 0 and rag_index.chunks:
        for round_idx in range(max_regen_rounds + 1):
            needed = ans_target - ans_stats.kept
            if needed <= 0:
                break
            ans_stats.regen_rounds_used = round_idx
            batch_ask = needed + (2 if round_idx == 0 else 1)
            sampled = _sample_stratified_chunks(
                rag_index.chunks, count=max(batch_ask, 4), round_idx=round_idx
            )
            prompt = load_prompt(
                "evalgen_answerable",
                brief=brief.strip(),
                requirements_json=req_json,
                sampled_chunks=_format_chunks_for_prompt(sampled),
                num_candidates=batch_ask,
                existing_questions=json.dumps(kept_questions, ensure_ascii=False),
            )
            gen = llm_client.generate_structured(
                prompt, _CandidateEvalList, role="generator", temperature=0.4
            )
            _validate_grounded_batch(
                gen.candidates,
                category="answerable",
                target=ans_target,
                stats=ans_stats,
                require_crossdoc=False,
            )

    # 2. OUT-OF-SCOPE BUCKET (seeded by ungrounded_topics first)
    oos_target = active_targets["out_of_scope"]
    oos_stats = drop_stats["out_of_scope"]

    def _validate_oos_batch(items: list[tuple[str, str]]) -> None:
        idx = 0
        workers = max(1, llm_client.config.concurrency)
        while oos_stats.kept < oos_target and idx < len(items):
            needed = oos_target - oos_stats.kept
            pending_llm: list[tuple[str, str, float, str]] = []
            seen_in_wave = list(kept_questions)

            while idx < len(items) and len(pending_llm) < needed and oos_stats.kept < oos_target:
                raw_q, subtype = items[idx]
                idx += 1
                oos_stats.generated += 1
                q = raw_q.strip()
                if is_duplicate_question(q, seen_in_wave):
                    _record_drop(oos_stats, q, "duplicate_question")
                    continue
                hits = rag_index.retrieve(q, top_k=3, score_threshold=0.0)
                top_score = max((h.score for h in hits), default=0.0)
                if top_score >= oos_similarity_threshold:
                    _record_drop(
                        oos_stats, q, f"high_retrieval_similarity:{top_score:.3f}"
                    )
                    continue
                if not hits:
                    oos_stats.kept += 1
                    kept_cases.append(
                        EvalCase(
                            id=_next_id("out_of_scope", oos_stats.kept),
                            category="out_of_scope",
                            subtype=subtype,
                            question=q,
                            expected_facts=[],
                            expected_sources=[],
                            should_refuse=True,
                            source_chunk_refs=[],
                            validation=EvalValidation(
                                fact_in_chunk_ok=True,
                                scope_ok=True,
                                notes="No indexed chunks retrieved.",
                            ),
                        )
                    )
                    kept_questions.append(q)
                    seen_in_wave.append(q)
                    continue
                seen_in_wave.append(q)
                ctx = _format_chunks_for_prompt([h.chunk for h in hits])
                pending_llm.append((q, subtype, top_score, ctx))

            if pending_llm:
                checks = run_bounded(
                    pending_llm,
                    lambda item: _check_chunk_answerability(
                        question=item[0], context_text=item[3], llm_client=llm_client
                    ),
                    max_workers=workers,
                )
                for (q, subtype, top_score, _ctx), check in zip(pending_llm, checks):
                    if oos_stats.kept >= oos_target:
                        break
                    if check.answerable:
                        _record_drop(oos_stats, q, "answered_by_retrieved_docs")
                        continue
                    oos_stats.kept += 1
                    kept_cases.append(
                        EvalCase(
                            id=_next_id("out_of_scope", oos_stats.kept),
                            category="out_of_scope",
                            subtype=subtype,
                            question=q,
                            expected_facts=[],
                            expected_sources=[],
                            should_refuse=True,
                            source_chunk_refs=[],
                            validation=EvalValidation(
                                fact_in_chunk_ok=True,
                                scope_ok=True,
                                notes=f"top_score={top_score:.3f}; {check.reason[:160]}",
                            ),
                        )
                    )
                    kept_questions.append(q)

    if oos_target > 0:
        seed_items = [
            (f"What specific details, rules, or values apply to {u.topic}?", "ungrounded_topic")
            for u in requirements.ungrounded_topics
        ]
        _validate_oos_batch(seed_items)

        for round_idx in range(max_regen_rounds + 1):
            needed = oos_target - oos_stats.kept
            if needed <= 0:
                break
            oos_stats.regen_rounds_used = round_idx
            batch_ask = needed + 2
            prompt = load_prompt(
                "evalgen_out_of_scope",
                brief=brief.strip(),
                requirements_json=req_json,
                inventory_summary=inv_summary,
                num_candidates=batch_ask,
                existing_questions=json.dumps(kept_questions, ensure_ascii=False),
            )
            gen = llm_client.generate_structured(
                prompt, _CandidateEvalList, role="generator", temperature=0.5
            )
            _validate_oos_batch(
                [
                    (
                        cand.question,
                        cand.subtype.strip() or "out_of_scope_domain",
                    )
                    for cand in gen.candidates
                ]
            )

    # 3. EDGE BUCKET (cross-doc + single-doc edge cases)
    edge_target = active_targets["edge"]
    edge_stats = drop_stats["edge"]
    if edge_target > 0 and rag_index.chunks:
        has_crossdoc = len(distinct_sources) >= 2
        if not has_crossdoc:
            warnings.append(
                "Skipped cross-document edge generation: corpus has fewer than 2 distinct source files."
            )

        for round_idx in range(max_regen_rounds + 1):
            needed = edge_target - edge_stats.kept
            if needed <= 0:
                break
            edge_stats.regen_rounds_used = round_idx

            if has_crossdoc:
                cross_ask = max(1, (needed + 1) // 2)
                pairs = _sample_crossdoc_pairs(
                    rag_index.chunks, count=cross_ask + 1, round_idx=round_idx
                )
                if pairs:
                    cross_prompt = load_prompt(
                        "evalgen_crossdoc",
                        brief=brief.strip(),
                        chunk_pairs=_format_pairs_for_prompt(pairs),
                        num_candidates=cross_ask + 1,
                        existing_questions=json.dumps(kept_questions, ensure_ascii=False),
                    )
                    cross_gen = llm_client.generate_structured(
                        cross_prompt,
                        _CandidateEvalList,
                        role="generator",
                        temperature=0.4,
                    )
                    _validate_grounded_batch(
                        cross_gen.candidates,
                        category="edge",
                        target=edge_target,
                        stats=edge_stats,
                        require_crossdoc=True,
                    )

            still_needed = edge_target - edge_stats.kept
            if still_needed > 0:
                sampled_edge = _sample_stratified_chunks(
                    rag_index.chunks, count=max(still_needed + 2, 4), round_idx=round_idx
                )
                edge_prompt = load_prompt(
                    "evalgen_edge",
                    brief=brief.strip(),
                    requirements_json=req_json,
                    sampled_chunks=_format_chunks_for_prompt(sampled_edge),
                    num_candidates=still_needed + 2,
                    existing_questions=json.dumps(kept_questions, ensure_ascii=False),
                )
                edge_gen = llm_client.generate_structured(
                    edge_prompt, _CandidateEvalList, role="generator", temperature=0.4
                )
                _validate_grounded_batch(
                    edge_gen.candidates,
                    category="edge",
                    target=edge_target,
                    stats=edge_stats,
                    require_crossdoc=False,
                )

    # 3b. OPTIONAL HARD EVAL TIER (--hard-evals, default OFF -> zero change when False)
    if hard_evals and hard_target > 0 and rag_index.chunks:
        has_crossdoc = len(distinct_sources) >= 2
        hard_end_target = edge_stats.kept + int(hard_target)
        for round_idx in range(max_regen_rounds + 1):
            needed = hard_end_target - edge_stats.kept
            if needed <= 0:
                break
            sampled_hard = _sample_stratified_chunks(
                rag_index.chunks, count=max(needed + 2, 4), round_idx=round_idx
            )
            pairs_hard = (
                _sample_crossdoc_pairs(
                    rag_index.chunks, count=max(2, (needed + 1) // 2), round_idx=round_idx
                )
                if has_crossdoc
                else []
            )
            hard_prompt = load_prompt(
                "evalgen_hard",
                brief=brief.strip(),
                requirements_json=req_json,
                sampled_chunks=_format_chunks_for_prompt(sampled_hard),
                chunk_pairs=(
                    _format_pairs_for_prompt(pairs_hard)
                    if pairs_hard
                    else "(no multi-document pairs; single-document corpus)"
                ),
                num_candidates=needed + 2,
                existing_questions=json.dumps(kept_questions, ensure_ascii=False),
            )
            hard_gen = llm_client.generate_structured(
                hard_prompt, _CandidateEvalList, role="generator", temperature=0.4
            )
            _validate_grounded_batch(
                hard_gen.candidates,
                category="edge",
                target=hard_end_target,
                stats=edge_stats,
                require_crossdoc=False,
                subtype_override="hard",
            )

    # Check bucket minimums loudly
    shortfalls: list[str] = []
    for bucket_name in ("answerable", "out_of_scope", "edge"):
        min_req = active_mins.get(bucket_name, 0)
        kept_cnt = drop_stats[bucket_name].kept
        if kept_cnt < min_req:
            shortfalls.append(
                f"SHORTFALL WARNING: bucket '{bucket_name}' kept {kept_cnt} < minimum {min_req} after {max_regen_rounds} regeneration rounds."
            )
    warnings.extend(shortfalls)

    drop_log = EvalDropLog(
        buckets=drop_stats,
        warnings=warnings,
        total_generated=sum(b.generated for b in drop_stats.values()),
        total_kept=sum(b.kept for b in drop_stats.values()),
        total_dropped=sum(b.dropped for b in drop_stats.values()),
    )

    if evals_out_path is not None:
        ep = Path(evals_out_path)
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(
            json.dumps(
                [c.model_dump(mode="json") for c in kept_cases],
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    if drop_log_out_path is not None:
        dp = Path(drop_log_out_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(drop_log.model_dump_json(indent=2), encoding="utf-8")

    if shortfalls and strict_minimums:
        raise EvalShortfallError(" ".join(shortfalls))

    return EvalGenerationResult(
        cases=kept_cases,
        drop_log=drop_log,
        warnings=warnings,
    )
