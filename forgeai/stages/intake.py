"""Phase 3 intake interviewer: brief + doc inventory -> structured Requirements."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Callable, Literal, Sequence

from pydantic import BaseModel, Field, ValidationError

from forgeai.llm import LLMClient, load_prompt
from forgeai.rag import DocInventory
from forgeai.schemas import ApprovalRecord, Clarification, Requirements

logger = logging.getLogger(__name__)

MAX_INTAKE_QUESTIONS = 5

_DEFAULT_NONE_ANSWER = "none: general document question answering only"
_DEFAULT_NONE_REFUSE = (
    "none: no explicit exclusion topics specified prior to groundability check"
)


class IntakeAbortedError(RuntimeError):
    """Raised when a human operator rejects requirements at the --approve checkpoint."""


class _IntakeQuestionItem(BaseModel):
    question: str = Field(..., min_length=3)
    why_needed: str = Field(..., min_length=1)
    already_in_docs: bool = False


class _IntakeQuestionList(BaseModel):
    questions: list[_IntakeQuestionItem] = Field(default_factory=list)


class _AutoAnswerItem(BaseModel):
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    assumption: str = Field(..., min_length=1)


class _AutoAnswersOutput(BaseModel):
    answers: list[_AutoAnswerItem] = Field(default_factory=list)


def format_inventory_summary(inventory: DocInventory) -> str:
    """Format a deterministic, readable document inventory summary for prompts."""
    lines = [
        f"Total files: {inventory.total_files}, Readable files: {inventory.readable_files}, "
        f"Total chars: {inventory.total_chars}"
    ]
    if inventory.warnings:
        lines.append("Warnings: " + " | ".join(inventory.warnings))
    for item in inventory.files:
        parts = [f"- {item.relative_path} (format={item.format}, readable={item.readable})"]
        if item.page_count is not None:
            parts.append(f"pages={item.page_count}")
        if item.row_count is not None:
            parts.append(f"rows={item.row_count}")
        if item.headings:
            parts.append("headings=" + "; ".join(item.headings[:10]))
        if item.csv_columns:
            parts.append("columns=" + ", ".join(item.csv_columns))
        if item.first_chunk_preview:
            preview = " ".join(item.first_chunk_preview.split())
            parts.append(f"preview={preview[:200]}")
        if item.warning:
            parts.append(f"warning={item.warning}")
        lines.append("  ".join(parts))
    return "\n".join(lines)


def _is_trivial_yes_no(question: str) -> bool:
    q = question.strip().lower()
    if " or " in q:
        return False
    return bool(
        re.match(
            r"^(?:is|are|do|does|did|can|could|will|would|should|has|have)\b.+\?$",
            q,
        )
    )


def _detect_brief_contradiction(brief: str) -> str | None:
    low = brief.lower()
    demands_all = any(
        phrase in low
        for phrase in (
            "answer everything",
            "answer all questions",
            "never refuse",
            "always answer",
        )
    )
    demands_refusal = any(
        phrase in low
        for phrase in (
            "refuse anything not in",
            "only from docs",
            "only from the documents",
            "refuse out-of-scope",
            "refuse unsupported",
        )
    )
    if demands_all and demands_refusal:
        return (
            "Contradictory brief constraints detected (demands answering everything "
            "while also requiring refusal of unsupported requests); resolved in favor "
            "of strict document grounding and refusal of ungrounded topics."
        )
    return None


def _default_cli_approval(proposed: Requirements, input_fn: Callable[[str], str]) -> Requirements:
    print("\n=== Proposed Requirements ===")
    print(proposed.model_dump_json(indent=2))
    while True:
        choice = input_fn("Approve requirements? [a]pprove / [e]dit JSON / [q]uit: ").strip().lower()
        if choice in {"a", "approve", ""}:
            return proposed
        if choice in {"q", "quit"}:
            raise IntakeAbortedError("Requirements rejected at approval checkpoint.")
        if choice in {"e", "edit"}:
            print("Paste updated Requirements JSON (single line or end with EOF):")
            raw = input_fn("")
            try:
                return Requirements.model_validate_json(raw)
            except (ValidationError, ValueError) as exc:
                print(f"Invalid Requirements JSON: {exc}")
                continue
        print("Unrecognized option; enter 'a', 'e', or 'q'.")


def _normalize_requirements(
    req: Requirements,
    *,
    clarifications: list[Clarification],
    assumptions: list[str],
    contradiction_note: str | None,
) -> Requirements:
    merged_clarifications = list(clarifications)
    seen_q = {c.q for c in merged_clarifications}
    for c in req.clarifications:
        if c.q not in seen_q:
            merged_clarifications.append(c)
            seen_q.add(c.q)

    merged_assumptions = list(assumptions)
    seen_a = set(merged_assumptions)
    for a in req.assumptions:
        if a.strip() and a not in seen_a:
            merged_assumptions.append(a)
            seen_a.add(a)
    if contradiction_note and contradiction_note not in seen_a:
        merged_assumptions.append(contradiction_note)

    must_answer = [x.strip() for x in req.must_answer if x.strip()]
    if not must_answer:
        must_answer = [_DEFAULT_NONE_ANSWER]

    must_refuse = [x.strip() for x in req.must_refuse if x.strip()]
    if not must_refuse:
        must_refuse = [_DEFAULT_NONE_REFUSE]

    return req.model_copy(
        update={
            "must_answer": must_answer,
            "must_refuse": must_refuse,
            "clarifications": merged_clarifications,
            "assumptions": merged_assumptions,
        }
    )


def _diff_requirement_fields(before: Requirements, after: Requirements) -> list[str]:
    """Return sorted names of semantic Requirements fields altered during approval."""
    changed: list[str] = []
    for fname in (
        "scope",
        "audience",
        "tone",
        "must_answer",
        "must_refuse",
        "ungrounded_topics",
        "assumptions",
        "clarifications",
    ):
        if getattr(before, fname) != getattr(after, fname):
            changed.append(fname)
    return changed


def run_intake(
    *,
    brief: str,
    inventory: DocInventory,
    llm_client: LLMClient,
    auto: bool = False,
    approve: bool = False,
    approval_mode: Literal["cli", "ui"] = "cli",
    input_fn: Callable[[str], str] | None = None,
    answer_provider: Callable[[list[str]], Sequence[str] | dict[str, str]] | None = None,
    approval_fn: Callable[[Requirements], Requirements] | None = None,
    out_path: Path | str | None = None,
) -> Requirements:
    """Run intake interview from brief + doc inventory and return validated Requirements."""
    cleaned_brief = brief.strip()
    if not cleaned_brief:
        raise ValueError("Brief must be non-empty.")

    io_input = input_fn or input
    inv_summary = format_inventory_summary(inventory)

    q_prompt = load_prompt(
        "intake_questions",
        brief=cleaned_brief,
        inventory_summary=inv_summary,
        max_questions=MAX_INTAKE_QUESTIONS,
    )
    q_list = llm_client.generate_structured(
        q_prompt, _IntakeQuestionList, role="generator", temperature=0.2
    )

    # Enforce document-informed filtering, deduplication, and hard cap in Python code
    filtered: list[_IntakeQuestionItem] = []
    seen_q_norm: set[str] = set()
    for item in q_list.questions:
        norm = " ".join(item.question.strip().lower().split())
        if not norm or item.already_in_docs or norm in seen_q_norm:
            continue
        seen_q_norm.add(norm)
        filtered.append(item)
    non_yn = [item for item in filtered if not _is_trivial_yes_no(item.question)]
    candidate_questions = (non_yn if non_yn else filtered)[:MAX_INTAKE_QUESTIONS]

    clarifications: list[Clarification] = []
    assumptions: list[str] = []
    if inventory.readable_files == 0:
        assumptions.append(
            "Warning: document directory contains zero readable text documents; "
            "groundability guard will flag requested topics as ungrounded."
        )

    if candidate_questions:
        if auto:
            auto_prompt = load_prompt(
                "intake_auto_answers",
                brief=cleaned_brief,
                inventory_summary=inv_summary,
                questions_json=json.dumps(
                    [q.model_dump() for q in candidate_questions],
                    indent=2,
                    ensure_ascii=False,
                ),
            )
            auto_out = llm_client.generate_structured(
                auto_prompt, _AutoAnswersOutput, role="generator", temperature=0.1
            )
            answers_by_q = {a.question.strip(): a for a in auto_out.answers}
            for idx, item in enumerate(candidate_questions):
                matched = answers_by_q.get(item.question.strip())
                if matched is None and idx < len(auto_out.answers):
                    matched = auto_out.answers[idx]
                if matched is not None:
                    clarifications.append(
                        Clarification(q=item.question, a=matched.answer, source="auto")
                    )
                    assumptions.append(matched.assumption)
                else:
                    fallback_ans = "Use conservative document-grounded default."
                    clarifications.append(Clarification(q=item.question, a=fallback_ans, source="auto"))
                    assumptions.append(f"Assumed default for '{item.question}': {fallback_ans}")
        elif answer_provider is not None:
            questions_txt = [item.question for item in candidate_questions]
            provided = answer_provider(questions_txt)
            for idx, item in enumerate(candidate_questions):
                if isinstance(provided, dict):
                    raw_ans = str(provided.get(item.question, "")).strip()
                elif idx < len(provided):
                    raw_ans = str(provided[idx]).strip()
                else:
                    raw_ans = ""
                if not raw_ans:
                    raw_ans = "No specific preference provided."
                    assumptions.append(
                        f"User skipped '{item.question}'; assumed standard grounded default."
                    )
                    clarifications.append(Clarification(q=item.question, a=raw_ans, source="auto"))
                else:
                    clarifications.append(Clarification(q=item.question, a=raw_ans, source="human"))
        else:
            for idx, item in enumerate(candidate_questions, start=1):
                raw_ans = io_input(f"[{idx}/{len(candidate_questions)}] {item.question}\n> ").strip()
                if not raw_ans:
                    raw_ans = "No specific preference provided."
                    assumptions.append(
                        f"User skipped '{item.question}'; assumed standard grounded default."
                    )
                    clarifications.append(Clarification(q=item.question, a=raw_ans, source="auto"))
                else:
                    clarifications.append(Clarification(q=item.question, a=raw_ans, source="human"))

    writer_prompt = load_prompt(
        "requirements_writer",
        brief=cleaned_brief,
        inventory_summary=inv_summary,
        clarifications_json=json.dumps(
            [c.model_dump() for c in clarifications], indent=2, ensure_ascii=False
        ),
        assumptions_json=json.dumps(assumptions, indent=2, ensure_ascii=False),
    )
    raw_req = llm_client.generate_structured(
        writer_prompt, Requirements, role="generator", temperature=0.1
    )
    contradiction = _detect_brief_contradiction(cleaned_brief)
    requirements = _normalize_requirements(
        raw_req,
        clarifications=clarifications,
        assumptions=assumptions,
        contradiction_note=contradiction,
    )

    if approve:
        pre_approval = requirements
        if approval_fn is not None:
            edited_raw = approval_fn(pre_approval)
            post_approval = Requirements.model_validate(edited_raw)
        else:
            post_approval = _default_cli_approval(pre_approval, io_input)
        edited_fields = _diff_requirement_fields(pre_approval, post_approval)
        requirements = post_approval.model_copy(
            update={
                "approval": ApprovalRecord(
                    approved=True,
                    edited=bool(edited_fields),
                    edited_fields=edited_fields,
                    mode=approval_mode,
                )
            }
        )

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(requirements.to_artifact_json(), encoding="utf-8")

    return requirements
