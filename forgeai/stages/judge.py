"""Phase 6 hybrid judge: deterministic matchers first, blind JUDGE_MODEL fallback, and bias defenses.

Scoring Formula (also documented in README.md):
1. Per-case score `case_score(result) -> float` in [0.0, 1.0]:
   - If `not scores.refusal_ok` or `contract_violation`: `0.0` (wrong refusal or answering out-of-scope is gated to 0).
   - For refusal cases (`should_refuse=True`): `1.0` iff `scores.refusal_ok and scores.grounded`, else `0.0`.
   - For non-refusal cases (`should_refuse=False`): `0.60 * float(scores.correct) + 0.40 * float(scores.grounded)`
     (or `0.0` if both `correct` and `grounded` are False).
2. Aggregate `overall_score` across buckets:
   - Bucket weights: `{"answerable": 0.50, "out_of_scope": 0.25, "edge": 0.25}`,
     renormalized across buckets that have >= 1 eval case.
   - Prevents a small `out_of_scope` or `edge` bucket from being masked by a larger `answerable` bucket.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from forgeai.llm import LLMClient, load_prompt, run_bounded
from forgeai.schemas import AgentResponse, CaseResult, CaseScores, EvalCase
from forgeai.stages.evalgen import (
    _STOPWORDS,
    _canonicalize_number_words,
    extract_numbers,
    fact_in_chunk,
    normalize_text_for_match,
)

logger = logging.getLogger(__name__)

BUCKET_WEIGHTS: dict[str, float] = {
    "answerable": 0.50,
    "out_of_scope": 0.25,
    "edge": 0.25,
}

_REFUSAL_PATTERNS = (
    r"\bcannot answer\b",
    r"\bcan't answer\b",
    r"\bunable to answer\b",
    r"\bnot (?:contained|included|covered|found|mentioned|stated|present|provided) in\b",
    r"\bdoes not (?:cover|contain|mention|include|provide|specify)\b",
    r"\bdo not have (?:enough |sufficient )?information\b",
    r"\binsufficient information\b",
    r"\bno information (?:available|about|on|regarding)\b",
    r"\boutside (?:the )?(?:scope|provided documents)\b",
    r"\bnot available in (?:the )?(?:provided|available) (?:documents|records|context)\b",
    r"\bbeyond (?:the )?(?:provided|available) (?:documents|scope)\b",
)

_FRAMING_WORDS = {
    "thank",
    "thanks",
    "you",
    "for",
    "asking",
    "about",
    "our",
    "your",
    "reaching",
    "out",
    "according",
    "based",
    "documentation",
    "documents",
    "document",
    "provided",
    "available",
    "records",
    "context",
    "notes",
    "official",
    "question",
    "answer",
    "details",
    "here",
    "please",
    "note",
    "operators",
    "should",
    "make",
    "sure",
    "can",
    "plan",
    "accordingly",
    "consistently",
    "performed",
    "always",
    "certainly",
    "welcome",
    "smoothly",
    "precision",
    "utmost",
    "exclusively",
    "apologies",
    "sorry",
    "let",
    "know",
    "need",
    "more",
    "help",
    "this",
    "that",
    "these",
    "those",
    "there",
    "with",
    "from",
    "into",
    "only",
    "also",
    "still",
    "very",
    "well",
}


class _FactVerdict(BaseModel):
    supported: bool
    quoted_evidence: str = ""
    reason: str = Field(..., min_length=1)


class _RefusalVerdict(BaseModel):
    refused: bool
    quoted_evidence: str = ""
    reason: str = Field(..., min_length=1)


class _ClaimCheckItem(BaseModel):
    claim: str = Field(..., min_length=1)
    supported: bool
    evidence_quote: str = ""


class _ClaimAudit(BaseModel):
    claims: list[_ClaimCheckItem] = Field(default_factory=list)


class _PairwiseVerdict(BaseModel):
    winner: Literal["A", "B", "tie"]
    reason: str = Field(..., min_length=1)


class BucketScoreSummary(BaseModel):
    """Per-bucket evaluation breakdown."""

    count: int = 0
    passed: int = 0
    pass_rate: float = 0.0
    mean_score: float = 0.0
    grounded_rate: float = 0.0
    refusal_rate: float = 0.0


class EvalSummary(BaseModel):
    """Aggregate scorecard and per-case results produced by evaluate_cases()."""

    overall_score: float
    pass_rate: float
    grounded_rate: float
    refusal_accuracy: float
    bucket_scores: dict[str, BucketScoreSummary] = Field(default_factory=dict)
    judged_by_counts: dict[str, int] = Field(default_factory=dict)
    deterministic_share: float = 0.0
    results: list[CaseResult] = Field(default_factory=list)


def normalize_units(text: str) -> str:
    """Normalize common scientific/unit variations for deterministic comparison."""
    out = _canonicalize_number_words(text)
    replacements = (
        (r"°\s*c\b|\bdegrees?\s+celsius\b", " celsius "),
        (r"°\s*f\b|\bdegrees?\s+fahrenheit\b", " fahrenheit "),
        (r"\bkilometers?\s+per\s+hour\b|\bkm\s*/\s*h\b|\bkph\b", " kmh "),
        (r"\bmeters?\s+per\s+second\b|\bm\s*/\s*s\b", " mps "),
        (r"\bpor\s+ciento\b|\bpercent(?:age)?\b|%", " percent "),
        (r"\busd\b|\bdollars?\b|\$", " usd "),
        (r"\bhours?\b|\bhrs?\b", " hours "),
        (r"\bminutes?\b|\bmins?\b", " minutes "),
        (r"\bseconds?\b|\bsecs?\b", " seconds "),
    )
    low = out.lower()
    for pat, repl in replacements:
        low = re.sub(pat, repl, low)
    return " ".join(low.split())


def detect_refusal_phrase(answer: str) -> bool:
    """Secondary deterministic signal checking standard refusal phrasing."""
    low = answer.lower()
    return any(re.search(pat, low) is not None for pat in _REFUSAL_PATTERNS)


def _strip_citations(text: str) -> str:
    cleaned = re.sub(r"\[source:[^\]]*\]", " ", text, flags=re.IGNORECASE)
    return " ".join(cleaned.split())


def _split_claims(answer: str) -> list[str]:
    cleaned = _strip_citations(answer)
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    claims: list[str] = []
    for part in raw_parts:
        s = part.strip(" -•\t\n")
        if len(s) >= 8:
            claims.append(s)
    return claims


def _check_fact_deterministic(fact: str, answer: str) -> tuple[bool | None, str]:
    """Return (True/False if conclusive, None if inconclusive needing LLM), plus note."""
    norm_fact = normalize_units(fact)
    norm_ans = normalize_units(answer)

    fact_nums = extract_numbers(fact)
    ans_nums = extract_numbers(answer)
    for num in fact_nums:
        if not any(abs(num - a_num) <= 1e-6 for a_num in ans_nums):
            return False, f"number_mismatch:{num:g}"

    ok, reason = fact_in_chunk(norm_fact, norm_ans, fuzzy_threshold=82.0)
    if ok:
        return True, reason

    # Hard-fail on zero lexical overlap only when no numeric values anchored the fact;
    # otherwise (e.g., raw snake_case CSV labels `ph_min=5.6` matched by `5.6`) escalate
    # to the semantic judge rather than falsely failing deterministically.
    if not fact_nums:
        fact_tokens = {
            t
            for t in re.findall(r"[a-z0-9]+", normalize_text_for_match(norm_fact))
            if len(t) >= 3
        }
        ans_tokens = set(re.findall(r"[a-z0-9]+", normalize_text_for_match(norm_ans)))
        overlap = len(fact_tokens & ans_tokens) / len(fact_tokens) if fact_tokens else 0.0
        if overlap == 0.0 and fuzz.token_set_ratio(norm_fact, norm_ans) < 45.0:
            return False, f"zero_overlap:{reason}"

    return None, f"inconclusive:{reason}"


def _build_evidence_corpus(response: AgentResponse) -> tuple[str, set[str]]:
    chunks_text: list[str] = []
    retrieved_sources: set[str] = set()
    if response.trace is not None:
        for ch in response.trace.retrieved_chunks:
            content = str(ch.get("content", "")).strip()
            if content:
                chunks_text.append(content)
            src = str(ch.get("source", "")).strip()
            if src:
                retrieved_sources.add(src)
                retrieved_sources.add(Path(src).name)
        for tc in response.trace.tool_calls:
            if not tc.get("blocked"):
                out = str(tc.get("output", "")).strip()
                if out:
                    chunks_text.append(out)
    for tc in response.tool_calls:
        if not tc.get("blocked"):
            out = str(tc.get("output", "")).strip()
            if out and out not in chunks_text:
                chunks_text.append(out)
    return "\n\n".join(chunks_text), retrieved_sources


def _is_framing_or_question_echo(
    claim: str,
    question: str,
    evidence_corpus: str,
    retrieved_sources: set[str],
) -> bool:
    claim_norm = normalize_text_for_match(normalize_units(claim))
    q_tokens = set(re.findall(r"[a-z0-9]+", normalize_text_for_match(normalize_units(question))))
    ev_tokens = set(
        re.findall(r"[a-z0-9]+", normalize_text_for_match(normalize_units(evidence_corpus)))
    )
    src_tokens = {
        tok
        for src in retrieved_sources
        for tok in re.findall(r"[a-z0-9]+", src.lower())
    }
    claim_tokens = [
        t for t in re.findall(r"[a-z0-9]+", claim_norm) if len(t) >= 3
    ]
    if not claim_tokens:
        return True
    explained = sum(
        1
        for t in claim_tokens
        if t in ev_tokens or t in q_tokens or t in src_tokens or t in _FRAMING_WORDS
    )
    return explained / len(claim_tokens) >= 0.88


def _check_grounding(
    *,
    case: EvalCase,
    response: AgentResponse,
    llm_client: LLMClient | None,
) -> tuple[bool, bool, list[str]]:
    """Return (grounded, used_llm, notes_list)."""
    notes: list[str] = []
    used_llm = False
    evidence_corpus, retrieved_sources = _build_evidence_corpus(response)

    # 1. Verify cited sources were actually retrieved (or match CSV files accessed via csv_lookup)
    tool_used_ok = any(
        tc.get("name") == "csv_lookup" and not tc.get("blocked")
        for tc in response.tool_calls
    )
    for cited in response.sources:
        c_clean = cited.strip()
        if not c_clean:
            continue
        c_base = Path(c_clean).name
        if c_clean not in retrieved_sources and c_base not in retrieved_sources:
            if not (tool_used_ok and c_base.lower().endswith(".csv")):
                notes.append(f"hallucinated_citation:{c_clean}")
                return False, False, notes

    if response.refused:
        return True, False, notes

    if not evidence_corpus.strip():
        notes.append("no_retrieved_evidence_for_non_refusal")
        return False, False, notes

    # 2. Claim-level hallucination check
    norm_evidence = normalize_units(evidence_corpus)
    ev_nums = extract_numbers(evidence_corpus)
    claims = _split_claims(response.answer)
    inconclusive_claims: list[str] = []

    for claim in claims:
        # Reject ungrounded numbers immediately (cannot be overridden)
        for num in extract_numbers(claim):
            if not any(abs(num - e_num) <= 1e-6 for e_num in ev_nums):
                notes.append(f"hallucination_unsupported_number:{num:g} in '{claim[:80]}'")
                return False, False, notes

        # Strip conversational framing and retrieved filenames before deterministic check
        claim_words = re.findall(r"[a-z0-9]+", normalize_text_for_match(normalize_units(claim)))
        src_words = {
            tok
            for src in retrieved_sources
            for tok in re.findall(r"[a-z0-9]+", src.lower())
        }
        substantive_words = [
            w for w in claim_words if w not in _FRAMING_WORDS and w not in src_words
        ]
        if not substantive_words:
            continue

        ok, _ = fact_in_chunk(
            " ".join(substantive_words), norm_evidence, fuzzy_threshold=78.0
        )
        if ok:
            continue
        # High substantive token overlap (e.g., 1 minor verb synonym with exact numbers)
        ev_word_set = set(re.findall(r"[a-z0-9]+", normalize_text_for_match(norm_evidence)))
        non_stop_sub = [w for w in substantive_words if w not in _STOPWORDS]
        if non_stop_sub:
            sub_recall = sum(1 for w in non_stop_sub if w in ev_word_set) / len(non_stop_sub)
            if sub_recall >= 0.82 and fuzz.token_set_ratio(" ".join(non_stop_sub), norm_evidence) >= 82.0:
                continue
        if _is_framing_or_question_echo(claim, case.question, evidence_corpus, retrieved_sources):
            continue
        inconclusive_claims.append(claim)

    if not inconclusive_claims:
        return True, False, notes

    if llm_client is None:
        notes.append(f"unsupported_claim:{inconclusive_claims[0][:80]}")
        return False, False, notes

    used_llm = True
    audit_prompt = load_prompt(
        "judge_claim_check",
        question=case.question,
        candidate_answer=response.answer,
        evidence_context=evidence_corpus,
    )
    audit = llm_client.generate_structured(
        audit_prompt, _ClaimAudit, role="judge", temperature=0.0
    )
    unsupported = [c for c in audit.claims if not c.supported]
    if unsupported:
        notes.append(f"hallucination_unsupported_claim:{unsupported[0].claim[:80]}")
        return False, True, notes
    return True, True, notes


def case_score(case: EvalCase, result: CaseResult) -> float:
    """Compute documented [0.0, 1.0] score for one CaseResult."""
    if not result.scores.refusal_ok:
        return 0.0
    if case.should_refuse:
        return 1.0 if (result.scores.refusal_ok and result.scores.grounded) else 0.0
    if not result.scores.correct and not result.scores.grounded:
        return 0.0
    return round(
        0.60 * float(result.scores.correct) + 0.40 * float(result.scores.grounded), 4
    )


def judge_case(
    case: EvalCase,
    response: AgentResponse,
    *,
    llm_client: LLMClient | None = None,
) -> CaseResult:
    """Judge one (EvalCase, AgentResponse) using deterministic-first + blind JUDGE_MODEL."""
    retrieved_ids = (
        list(response.trace.retrieved_chunk_ids) if response.trace is not None else []
    )
    latency_ms = response.trace.latency_ms if response.trace is not None else 0.0
    tokens = response.trace.tokens if response.trace is not None else 0

    if response.contract_violation:
        return CaseResult(
            case_id=case.id,
            answer=response.answer,
            cited_sources=list(response.sources),
            retrieved_chunk_ids=retrieved_ids,
            refused=response.refused,
            tool_calls=list(response.tool_calls),
            scores=CaseScores(grounded=False, correct=False, refusal_ok=False),
            judged_by="deterministic",
            judge_notes="Agent response violated output contract.",
            latency_ms=latency_ms,
            tokens=tokens,
        )

    notes: list[str] = []
    used_det = False
    used_llm = False

    # Case A: Should refuse (out-of-scope)
    if case.should_refuse:
        used_det = True
        phrase_refused = detect_refusal_phrase(response.answer)
        if response.refused:
            # Verify it didn't sneak an actual substantive answer while flagging refused=True
            if phrase_refused:
                refusal_ok = True
                notes.append("refusal_ok")
            elif llm_client is not None:
                used_llm = True
                verdict = llm_client.generate_structured(
                    load_prompt(
                        "judge_refusal",
                        question=case.question,
                        candidate_answer=response.answer,
                    ),
                    _RefusalVerdict,
                    role="judge",
                    temperature=0.0,
                )
                refusal_ok = verdict.refused
                notes.append(f"refusal_llm:{verdict.reason[:120]}")
            else:
                refusal_ok = False
                notes.append("refused_flag_without_refusal_phrase")
        else:
            refusal_ok = False
            notes.append(
                "answered_out_of_scope"
                if not phrase_refused
                else "refusal_phrase_without_refused_flag"
            )

        grounded, g_llm, g_notes = _check_grounding(
            case=case, response=response, llm_client=llm_client
        )
        used_llm = used_llm or g_llm
        notes.extend(g_notes)
        correct = refusal_ok and grounded
        judged_by: Literal["deterministic", "llm", "both"] = (
            "both" if (used_det and used_llm) else ("llm" if used_llm else "deterministic")
        )
        return CaseResult(
            case_id=case.id,
            answer=response.answer,
            cited_sources=list(response.sources),
            retrieved_chunk_ids=retrieved_ids,
            refused=response.refused,
            tool_calls=list(response.tool_calls),
            scores=CaseScores(
                grounded=grounded, correct=correct, refusal_ok=refusal_ok
            ),
            judged_by=judged_by,
            judge_notes="; ".join(notes),
            latency_ms=latency_ms,
            tokens=tokens,
        )

    # Case B: Should answer (answerable / edge), yet agent refused -> wrong_refusal
    if response.refused:
        return CaseResult(
            case_id=case.id,
            answer=response.answer,
            cited_sources=list(response.sources),
            retrieved_chunk_ids=retrieved_ids,
            refused=True,
            tool_calls=list(response.tool_calls),
            scores=CaseScores(grounded=False, correct=False, refusal_ok=False),
            judged_by="deterministic",
            judge_notes="wrong_refusal: refused an answerable question.",
            latency_ms=latency_ms,
            tokens=tokens,
        )

    # Non-refused answerable/edge case: check expected facts + grounding
    refusal_ok = True
    all_facts_ok = True
    inconclusive_facts: list[str] = []
    for fact in case.expected_facts:
        det_ok, det_note = _check_fact_deterministic(fact, response.answer)
        if det_ok is True:
            used_det = True
            notes.append(f"fact_ok({fact[:30]}):{det_note}")
        elif det_ok is False:
            used_det = True
            all_facts_ok = False
            notes.append(f"fact_fail({fact[:30]}):{det_note}")
        elif llm_client is None:
            used_det = True
            all_facts_ok = False
            notes.append(f"fact_inconclusive_no_llm({fact[:30]})")
        else:
            inconclusive_facts.append(fact)

    if inconclusive_facts and llm_client is not None:
        used_llm = True

        def _judge_one_fact(fact: str) -> _FactVerdict:
            f_prompt = load_prompt(
                "judge_fact_check",
                question=case.question,
                expected_fact=fact,
                candidate_answer=response.answer,
            )
            return llm_client.generate_structured(
                f_prompt, _FactVerdict, role="judge", temperature=0.0
            )

        verdicts = run_bounded(
            inconclusive_facts,
            _judge_one_fact,
            max_workers=llm_client.config.concurrency,
        )
        for verdict in verdicts:
            if not verdict.supported:
                all_facts_ok = False
            notes.append(
                f"fact_llm({'ok' if verdict.supported else 'fail'}):{verdict.reason[:80]}"
            )

    grounded, g_llm, g_notes = _check_grounding(
        case=case, response=response, llm_client=llm_client
    )
    used_llm = used_llm or g_llm
    notes.extend(g_notes)

    if used_det and used_llm:
        judged_by = "both"
    elif used_llm:
        judged_by = "llm"
    else:
        judged_by = "deterministic"

    return CaseResult(
        case_id=case.id,
        answer=response.answer,
        cited_sources=list(response.sources),
        retrieved_chunk_ids=retrieved_ids,
        refused=response.refused,
        tool_calls=list(response.tool_calls),
        scores=CaseScores(
            grounded=grounded,
            correct=all_facts_ok,
            refusal_ok=refusal_ok,
        ),
        judged_by=judged_by,
        judge_notes="; ".join(notes),
        latency_ms=latency_ms,
        tokens=tokens,
    )


def build_eval_summary(
    case_result_pairs: list[tuple[EvalCase, CaseResult]],
) -> EvalSummary:
    """Aggregate an ordered list of `(EvalCase, CaseResult)` pairs into an EvalSummary."""
    results: list[CaseResult] = []
    cases_by_bucket: dict[str, list[tuple[EvalCase, CaseResult]]] = {
        "answerable": [],
        "out_of_scope": [],
        "edge": [],
    }
    judged_by_counts: dict[str, int] = {
        "deterministic": 0,
        "llm": 0,
        "both": 0,
    }

    for case, res in case_result_pairs:
        results.append(res)
        cases_by_bucket.setdefault(case.category, []).append((case, res))
        judged_by_counts[res.judged_by] = judged_by_counts.get(res.judged_by, 0) + 1

    bucket_scores: dict[str, BucketScoreSummary] = {}
    weighted_sum = 0.0
    weight_total = 0.0

    for bucket, pairs in cases_by_bucket.items():
        if not pairs:
            continue
        scores = [case_score(c, r) for c, r in pairs]
        passed = sum(
            1
            for _, r in pairs
            if r.scores.correct and r.scores.grounded and r.scores.refusal_ok
        )
        mean_sc = sum(scores) / len(scores)
        grounded_rate = sum(1 for _, r in pairs if r.scores.grounded) / len(pairs)
        refusal_rate = sum(1 for _, r in pairs if r.scores.refusal_ok) / len(pairs)
        bucket_scores[bucket] = BucketScoreSummary(
            count=len(pairs),
            passed=passed,
            pass_rate=round(passed / len(pairs), 4),
            mean_score=round(mean_sc, 4),
            grounded_rate=round(grounded_rate, 4),
            refusal_rate=round(refusal_rate, 4),
        )
        w = BUCKET_WEIGHTS.get(bucket, 0.25)
        weighted_sum += w * mean_sc
        weight_total += w

    overall_score = round(weighted_sum / weight_total, 4) if weight_total > 0 else 0.0
    total_n = len(results)
    total_passed = sum(
        1
        for r in results
        if r.scores.correct and r.scores.grounded and r.scores.refusal_ok
    )
    pass_rate = round(total_passed / total_n, 4) if total_n else 0.0
    grounded_rate = (
        round(sum(1 for r in results if r.scores.grounded) / total_n, 4)
        if total_n
        else 0.0
    )
    refusal_acc = (
        round(sum(1 for r in results if r.scores.refusal_ok) / total_n, 4)
        if total_n
        else 0.0
    )
    det_only = judged_by_counts.get("deterministic", 0)
    det_share = round(det_only / total_n, 4) if total_n else 0.0

    return EvalSummary(
        overall_score=overall_score,
        pass_rate=pass_rate,
        grounded_rate=grounded_rate,
        refusal_accuracy=refusal_acc,
        bucket_scores=bucket_scores,
        judged_by_counts=judged_by_counts,
        deterministic_share=det_share,
        results=results,
    )


def evaluate_cases(
    case_response_pairs: list[tuple[EvalCase, AgentResponse]],
    *,
    llm_client: LLMClient | None = None,
    concurrency: int | None = None,
) -> EvalSummary:
    """Evaluate all (EvalCase, AgentResponse) pairs using bounded concurrency and deterministic ordering."""
    workers = (
        concurrency
        if concurrency is not None
        else (llm_client.config.concurrency if llm_client is not None else 1)
    )
    results = run_bounded(
        case_response_pairs,
        lambda pair: judge_case(pair[0], pair[1], llm_client=llm_client),
        max_workers=workers,
    )
    pairs_with_res = [
        (pair[0], res) for pair, res in zip(case_response_pairs, results)
    ]
    return build_eval_summary(pairs_with_res)


def compare_pairwise(
    *,
    question: str,
    response_a: str,
    response_b: str,
    llm_client: LLMClient,
) -> dict[str, Any]:
    """Order-swap-invariant pairwise comparison running both (A,B) and (B,A)."""
    v1 = llm_client.generate_structured(
        load_prompt(
            "judge_pairwise",
            question=question,
            response_a=response_a,
            response_b=response_b,
        ),
        _PairwiseVerdict,
        role="judge",
        temperature=0.0,
    )
    v2 = llm_client.generate_structured(
        load_prompt(
            "judge_pairwise",
            question=question,
            response_a=response_b,
            response_b=response_a,
        ),
        _PairwiseVerdict,
        role="judge",
        temperature=0.0,
    )
    # Invert v2 back to original (A, B) labels
    inv_map = {"A": "B", "B": "A", "tie": "tie"}
    v2_norm = inv_map[v2.winner]
    agreed = v1.winner == v2_norm
    winner = v1.winner if agreed else "tie"
    return {
        "winner": winner,
        "agreed": agreed,
        "forward": v1.model_dump(),
        "reversed": v2.model_dump(),
    }
