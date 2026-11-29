"""Phase 3 groundability guard: verify brief topics against indexed documents."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from forgeai.llm import LLMClient, load_prompt, run_bounded
from forgeai.rag import RAGIndex
from forgeai.schemas import Requirements, UngroundedTopic

logger = logging.getLogger(__name__)


class AllTopicsUngroundedError(RuntimeError):
    """Raised when every extracted topic from the brief is ungrounded in the documents."""


class _TopicSpec(BaseModel):
    name: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)


class _ExtractedTopics(BaseModel):
    topics: list[_TopicSpec] = Field(default_factory=list)


class _TopicVerdict(BaseModel):
    verdict: Literal["yes", "partial", "no"]
    quoted_evidence: str = Field(default="")
    explanation: str = Field(..., min_length=1)


class TopicGroundabilityResult(BaseModel):
    """Per-topic verification record combining retrieval similarity and LLM verdict."""

    topic: str
    query: str
    top_score: float
    retrieved_sources: list[str] = Field(default_factory=list)
    llm_verdict: Literal["yes", "partial", "no"]
    quoted_evidence: str
    explanation: str
    status: Literal["supported", "partial", "ungrounded"]


class GroundabilityReport(BaseModel):
    """Complete groundability report saved as groundability.json."""

    similarity_threshold: float
    topics: list[TopicGroundabilityResult] = Field(default_factory=list)
    supported_count: int = 0
    partial_count: int = 0
    ungrounded_count: int = 0
    all_ungrounded: bool = False


def _combine_signals(
    *, top_score: float, similarity_threshold: float, verdict: Literal["yes", "partial", "no"]
) -> Literal["supported", "partial", "ungrounded"]:
    similarity_high = top_score >= similarity_threshold
    if verdict == "yes" and similarity_high:
        return "supported"
    if verdict == "no" and not similarity_high:
        return "ungrounded"
    return "partial"


_SPECULATIVE_REFUSAL_HINTS = (
    "lack of grounding",
    "not grounded",
    "ungrounded",
    "not in docs",
    "not in documents",
    "missing from",
    "preview",
)


def _is_stale_speculative_refusal(
    refuse_item: str, verified_results: list[TopicGroundabilityResult]
) -> TopicGroundabilityResult | None:
    low = refuse_item.lower()
    if not any(hint in low for hint in _SPECULATIVE_REFUSAL_HINTS):
        return None
    ref_tokens = {w for w in re.findall(r"[a-z0-9]+", low) if len(w) >= 4}
    for vr in verified_results:
        topic_tokens = {
            w for w in re.findall(r"[a-z0-9]+", vr.topic.lower()) if len(w) >= 4
        }
        shared = ref_tokens & topic_tokens
        if len(shared) >= 2 or fuzz.token_set_ratio(vr.topic.lower(), low) >= 75.0:
            return vr
    return None


def run_groundability(
    *,
    brief: str,
    requirements: Requirements,
    rag_index: RAGIndex,
    llm_client: LLMClient,
    similarity_threshold: float = 0.74,
    top_k: int = 4,
    out_path: Path | str | None = None,
) -> tuple[Requirements, GroundabilityReport]:
    """Verify every brief capability against `rag_index` and flag ungrounded topics."""
    extract_prompt = load_prompt(
        "topic_extractor",
        brief=brief.strip(),
        requirements_json=requirements.model_dump_json(indent=2),
    )
    extracted = llm_client.generate_structured(
        extract_prompt, _ExtractedTopics, role="generator", temperature=0.0
    )
    raw_topics = extracted.topics or [
        _TopicSpec(
            name=requirements.scope,
            query=brief.strip()[:250] or requirements.scope,
            rationale="Primary brief scope",
        )
    ]
    topics: list[_TopicSpec] = []
    seen_topic_names: set[str] = set()
    for spec in raw_topics:
        key = " ".join(spec.name.strip().lower().split())
        if key and key not in seen_topic_names:
            seen_topic_names.add(key)
            topics.append(spec)

    def _check_topic(spec: _TopicSpec) -> TopicGroundabilityResult:
        hits = rag_index.retrieve(spec.query, top_k=top_k, score_threshold=0.0)
        top_score = max((h.score for h in hits), default=0.0)
        sources = list(
            dict.fromkeys(str(h.chunk.metadata.get("source", "unknown")) for h in hits)
        )

        if not hits:
            verdict_obj = _TopicVerdict(
                verdict="no",
                quoted_evidence="(No indexed chunks matched or corpus is empty.)",
                explanation="No chunks were retrieved from the document index for this topic.",
            )
        else:
            ctx = "\n\n---\n\n".join(
                f"[{i}] (source={h.chunk.metadata.get('source', 'unknown')}, score={h.score:.3f})\n{h.chunk.page_content}"
                for i, h in enumerate(hits, start=1)
            )
            verdict_prompt = load_prompt(
                "groundability_verdict",
                topic_name=spec.name,
                topic_rationale=spec.rationale,
                retrieved_context=ctx,
            )
            verdict_obj = llm_client.generate_structured(
                verdict_prompt, _TopicVerdict, role="generator", temperature=0.0
            )

        status = _combine_signals(
            top_score=top_score,
            similarity_threshold=similarity_threshold,
            verdict=verdict_obj.verdict,
        )
        return TopicGroundabilityResult(
            topic=spec.name,
            query=spec.query,
            top_score=round(float(top_score), 4),
            retrieved_sources=sources,
            llm_verdict=verdict_obj.verdict,
            quoted_evidence=verdict_obj.quoted_evidence.strip()
            or "(no verbatim quote returned)",
            explanation=verdict_obj.explanation.strip(),
            status=status,
        )

    results = run_bounded(
        topics,
        _check_topic,
        max_workers=llm_client.config.concurrency,
    )

    supported_count = sum(1 for r in results if r.status == "supported")
    partial_count = sum(1 for r in results if r.status == "partial")
    ungrounded_count = sum(1 for r in results if r.status == "ungrounded")
    all_ungrounded = bool(results) and ungrounded_count == len(results)

    report = GroundabilityReport(
        similarity_threshold=similarity_threshold,
        topics=results,
        supported_count=supported_count,
        partial_count=partial_count,
        ungrounded_count=ungrounded_count,
        all_ungrounded=all_ungrounded,
    )

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    if all_ungrounded:
        summary = "; ".join(
            f"{r.topic} (score={r.top_score:.2f}, verdict={r.llm_verdict}: {r.explanation})"
            for r in results
        )
        raise AllTopicsUngroundedError(
            f"Aborting generation: all {len(results)} extracted topic(s) are ungrounded in the documents. "
            f"Details: {summary}"
        )

    updated_ungrounded = list(requirements.ungrounded_topics)
    seen_ungrounded = {u.topic.lower() for u in updated_ungrounded}

    verified_supported = [
        r
        for r in results
        if r.status == "supported" or (r.status == "partial" and r.llm_verdict == "yes")
    ]
    updated_assumptions = list(requirements.assumptions)

    # Drop placeholder "none: ..." and reconcile any speculative preview-only exclusions
    # now contradicted by full indexed corpus evidence.
    updated_refuse: list[str] = []
    for item in requirements.must_refuse:
        if item.lower().startswith("none:"):
            continue
        matched_verified = _is_stale_speculative_refusal(item, verified_supported)
        if matched_verified is not None:
            updated_assumptions.append(
                f"Reconciled tentative intake refusal '{item}' after full corpus verification marked '{matched_verified.topic}' supported."
            )
            continue
        updated_refuse.append(item)

    seen_refuse = {x.lower() for x in updated_refuse}

    for r in results:
        if r.status == "ungrounded":
            ev = (
                f"top_score={r.top_score:.3f} (< {similarity_threshold}), "
                f"verdict={r.llm_verdict}; evidence='{r.quoted_evidence[:160]}'; {r.explanation}"
            )
            if r.topic.lower() not in seen_ungrounded:
                updated_ungrounded.append(UngroundedTopic(topic=r.topic, evidence=ev))
                seen_ungrounded.add(r.topic.lower())
            if r.topic.lower() not in seen_refuse:
                updated_refuse.append(r.topic)
                seen_refuse.add(r.topic.lower())
        elif r.status == "partial":
            updated_assumptions.append(
                f"Partial grounding for '{r.topic}' (top_score={r.top_score:.3f}, "
                f"verdict={r.llm_verdict}): {r.explanation}"
            )

    if not updated_refuse:
        updated_refuse = [
            "none: all evaluated brief topics showed at least partial document grounding"
        ]

    updated_requirements = requirements.model_copy(
        update={
            "ungrounded_topics": updated_ungrounded,
            "must_refuse": updated_refuse,
            "assumptions": updated_assumptions,
        }
    )
    return updated_requirements, report
