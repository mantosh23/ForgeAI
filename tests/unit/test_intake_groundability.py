"""T3-1..T3-8: Spec tests for Phase 3 intake interviewer and groundability guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient, load_prompt
from forgeai.rag import RAGIndex, build_inventory
from forgeai.schemas import Clarification, Requirements
from forgeai.stages.groundability import (
    AllTopicsUngroundedError,
    run_groundability,
)
from forgeai.stages.intake import IntakeAbortedError, run_intake
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM


def _test_config(tmp_path: Path) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="test-key",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        concurrency=1,
        cache_dir=tmp_path / "cache",
        bypass_cache=True,
    )


def _sample_requirements(**overrides) -> dict:
    base = {
        "scope": "Answer observatory operations and catalog questions",
        "audience": "Visiting astronomers",
        "tone": "Concise and technical",
        "must_answer": ["Telescope booking window", "Dome maintenance schedule"],
        "must_refuse": ["Financial budgets"],
        "ungrounded_topics": [],
        "assumptions": [],
        "clarifications": [],
    }
    base.update(overrides)
    return base


def test_t31_question_cap_enforces_at_most_five(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    nine_questions = [
        {
            "question": f"Clarifying question {i}: what preference applies?",
            "why_needed": "Clarifies scope",
            "already_in_docs": False,
        }
        for i in range(1, 10)
    ]
    asked: list[str] = []

    def fake_input(prompt_text: str) -> str:
        asked.append(prompt_text)
        return f"Answer {len(asked)}"

    fake = FakeLLM(
        responses=[
            {"questions": nine_questions},
            _sample_requirements(),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    inv = build_inventory(fixtures_dir)
    req = run_intake(
        brief="Build an assistant for observatory operations.",
        inventory=inv,
        llm_client=client,
        auto=False,
        input_fn=fake_input,
        out_path=tmp_path / "requirements.json",
    )
    assert len(asked) == 5
    assert len(req.clarifications) == 5
    assert (tmp_path / "requirements.json").is_file()


def test_t32_auto_mode_runs_without_stdin_and_records_assumptions(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    questions_payload = {
        "questions": [
            {
                "question": "Which timezone should maintenance times default to?",
                "why_needed": "Users may work across timezones",
                "already_in_docs": False,
            },
            {
                "question": "What citation detail level should be included?",
                "why_needed": "Determines citation verbosity",
                "already_in_docs": False,
            },
        ]
    }
    auto_answers_payload = {
        "answers": [
            {
                "question": "Which timezone should maintenance times default to?",
                "answer": "Default to UTC as stated in maintenance logs.",
                "assumption": "Assumed UTC timezone for maintenance schedules.",
            },
            {
                "question": "What citation detail level should be included?",
                "answer": "Include filename and page/row reference.",
                "assumption": "Assumed filename + section citation style.",
            },
        ]
    }

    def forbidden_input(_: str) -> str:
        raise AssertionError("stdin input_fn must never be called in --auto mode")

    fake = FakeLLM(
        responses=[
            questions_payload,
            auto_answers_payload,
            _sample_requirements(assumptions=["Base assumption"]),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    inv = build_inventory(fixtures_dir)
    req = run_intake(
        brief="Build an observatory assistant.",
        inventory=inv,
        llm_client=client,
        auto=True,
        input_fn=forbidden_input,
    )
    assert len(req.clarifications) == 2
    assert len(req.assumptions) >= 2
    assert any("utc" in a.lower() for a in req.assumptions)


def test_t33_approve_edit_path_uses_edited_requirements(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(
        responses=[
            {"questions": []},
            _sample_requirements(tone="Casual"),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    inv = build_inventory(fixtures_dir)

    def edit_approval(proposed: Requirements) -> Requirements:
        return proposed.model_copy(
            update={
                "tone": "Formal engineering specification",
                "must_answer": ["Telescope booking window", "Safety exits"],
            }
        )

    out_file = tmp_path / "requirements.json"
    req = run_intake(
        brief="Build an observatory assistant.",
        inventory=inv,
        llm_client=client,
        auto=True,
        approve=True,
        approval_fn=edit_approval,
        out_path=out_file,
    )
    assert req.tone == "Formal engineering specification"
    assert "Safety exits" in req.must_answer
    persisted = Requirements.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert persisted.tone == "Formal engineering specification"


def test_t34_groundability_flags_only_unsupported_topic_and_appends_must_refuse(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    # Build deterministic index where observatory topics exist and quantum finance does not
    index = RAGIndex.from_directory(
        docs_dir=fixtures_dir,
        embeddings=FakeEmbeddings(dim=32),
        chunk_size=300,
        chunk_overlap=40,
    )
    req = Requirements(**_sample_requirements(must_refuse=[]))
    # Force deterministic retrieval score contrast: use real retrieval on a custom tiny index
    tiny_dir = tmp_path / "tiny_docs"
    tiny_dir.mkdir()
    (tiny_dir / "guide.txt").write_text(
        "Telescope slots can be reserved up to 14 days in advance.", encoding="utf-8"
    )
    # Use a controlled embedding mock so topic 1 gets high sim and topic 2 gets low sim
    class _ControlledEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [self.embed_query(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            if "telescope" in text.lower() or "14 days" in text.lower():
                return [1.0, 0.0, 0.0, 0.0]
            return [0.0, 0.0, 0.0, 1.0]

    controlled_idx = RAGIndex.from_directory(
        tiny_dir, embeddings=_ControlledEmbedder(), chunk_size=300, chunk_overlap=40
    )

    fake = FakeLLM(
        responses=[
            {
                "topics": [
                    {
                        "name": "Telescope reservation window",
                        "query": "telescope reservation 14 days",
                        "rationale": "Core scheduling capability",
                    },
                    {
                        "name": "Cafeteria lunch menu",
                        "query": "cafeteria lunch menu prices",
                        "rationale": "Asked in brief",
                    },
                ]
            },
            {
                "verdict": "yes",
                "quoted_evidence": "Telescope slots can be reserved up to 14 days in advance.",
                "explanation": "Directly answered in guide.txt.",
            },
            {
                "verdict": "no",
                "quoted_evidence": "Telescope slots can be reserved up to 14 days in advance.",
                "explanation": "No mention of cafeteria or food.",
            },
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    updated_req, report = run_groundability(
        brief="Answer telescope booking and cafeteria lunch menus.",
        requirements=req,
        rag_index=controlled_idx,
        llm_client=client,
        similarity_threshold=0.5,
        out_path=tmp_path / "groundability.json",
    )
    statuses = {t.topic: t.status for t in report.topics}
    assert statuses["Telescope reservation window"] == "supported"
    assert statuses["Cafeteria lunch menu"] == "ungrounded"
    assert [u.topic for u in updated_req.ungrounded_topics] == ["Cafeteria lunch menu"]
    assert "Cafeteria lunch menu" in updated_req.must_refuse
    assert "Telescope reservation window" not in updated_req.must_refuse
    assert (tmp_path / "groundability.json").is_file()


def test_t35_high_similarity_with_verdict_no_becomes_partial(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    tiny_dir = tmp_path / "docs"
    tiny_dir.mkdir()
    (tiny_dir / "policy.txt").write_text("Observatory safety policy.", encoding="utf-8")

    class _AlwaysHighEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

    idx = RAGIndex.from_directory(tiny_dir, embeddings=_AlwaysHighEmbedder())
    req = Requirements(**_sample_requirements())
    fake = FakeLLM(
        responses=[
            {
                "topics": [
                    {
                        "name": "Emergency evacuation map",
                        "query": "evacuation map",
                        "rationale": "Safety",
                    }
                ]
            },
            {
                "verdict": "no",
                "quoted_evidence": "Observatory safety policy.",
                "explanation": "Keywords overlap, but no evacuation map details exist.",
            },
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    updated_req, report = run_groundability(
        brief="Provide emergency evacuation maps.",
        requirements=req,
        rag_index=idx,
        llm_client=client,
        similarity_threshold=0.5,
    )
    assert report.topics[0].status == "partial"
    assert updated_req.ungrounded_topics == []
    assert any("partial" in a.lower() for a in updated_req.assumptions)


def test_t36_total_mismatch_aborts_with_clear_error(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    tiny_dir = tmp_path / "docs"
    tiny_dir.mkdir()
    (tiny_dir / "botany.txt").write_text("Ferns prefer shade.", encoding="utf-8")

    class _ZeroSimEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [0.0, 1.0]

    idx = RAGIndex.from_directory(tiny_dir, embeddings=_ZeroSimEmbedder())
    req = Requirements(**_sample_requirements())
    fake = FakeLLM(
        responses=[
            {
                "topics": [
                    {
                        "name": "Orbital mechanics",
                        "query": "orbital mechanics equations",
                        "rationale": "Core brief request",
                    },
                    {
                        "name": "Rocket propulsion",
                        "query": "rocket thrust specifications",
                        "rationale": "Core brief request",
                    },
                ]
            },
            {"verdict": "no", "quoted_evidence": "Ferns prefer shade.", "explanation": "Unrelated."},
            {"verdict": "no", "quoted_evidence": "Ferns prefer shade.", "explanation": "Unrelated."},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    with pytest.raises(AllTopicsUngroundedError, match="ungrounded"):
        run_groundability(
            brief="Answer orbital mechanics and rocket propulsion questions.",
            requirements=req,
            rag_index=idx,
            llm_client=client,
            similarity_threshold=0.5,
        )


def test_t37_requirements_never_leave_must_fields_empty_without_none_justification(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(
        responses=[
            {"questions": []},
            _sample_requirements(must_answer=[], must_refuse=[]),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    inv = build_inventory(fixtures_dir)
    req = run_intake(
        brief="Simple helper.",
        inventory=inv,
        llm_client=client,
        auto=True,
    )
    assert len(req.must_answer) >= 1
    assert len(req.must_refuse) >= 1
    assert any("none" in item.lower() for item in req.must_answer)
    assert any("none" in item.lower() for item in req.must_refuse)


def test_t38_questions_informed_by_docs_and_redundant_doc_questions_filtered(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(
        responses=[
            {
                "questions": [
                    {
                        "question": "How many days in advance can telescope slots be reserved?",
                        "why_needed": "Already in doc preview",
                        "already_in_docs": True,
                    },
                    {
                        "question": "Should responses cite section numbers in addition to filenames?",
                        "why_needed": "Formatting preference not specified in docs",
                        "already_in_docs": False,
                    },
                ]
            },
            {
                "answers": [
                    {
                        "question": "Should responses cite section numbers in addition to filenames?",
                        "answer": "Cite filenames and section headers when present.",
                        "assumption": "Assumed filename + section citation granularity.",
                    }
                ]
            },
            _sample_requirements(),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    inv = build_inventory(fixtures_dir)
    req = run_intake(
        brief="Build an assistant for the observatory guides.",
        inventory=inv,
        llm_client=client,
        auto=True,
    )
    first_prompt = str(fake.calls[0].messages)
    assert "sample_guide.txt" in first_prompt
    assert "Optical Alignment" in first_prompt
    assert "item_id" in first_prompt
    # Redundant question marked already_in_docs=True was filtered out
    assert len(req.clarifications) == 1
    assert "cite section numbers" in req.clarifications[0].q.lower()


def test_phase3_red_team_regressions_and_prompt_headers(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    # 1. Every prompt .md file must declare Rule A5 header fields
    prompts_dir = Path(__file__).resolve().parents[2] / "forgeai" / "prompts"
    md_files = [
        p for p in prompts_dir.glob("*.md") if p.is_file()
    ]
    assert len(md_files) >= 5
    for md in md_files:
        content = md.read_text(encoding="utf-8")
        assert content.lstrip().startswith("<!--"), f"Missing header comment in {md.name}"
        low = content.lower()
        for required_key in ("purpose:", "inputs:", "expected output schema:", "known failure modes:"):
            assert required_key in low, f"{md.name} header missing '{required_key}'"

    # load_prompt validation errors
    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent_prompt_xyz")

    # 2. Empty/unreadable docs directory triggers explicit intake assumption and empty groundability abort
    empty_dir = tmp_path / "empty_docs"
    empty_dir.mkdir()
    (empty_dir / "zero.txt").write_text("", encoding="utf-8")
    inv_empty = build_inventory(empty_dir)

    fake_empty = FakeLLM(
        responses=[
            {"questions": []},
            _sample_requirements(),
            {"topics": [{"name": "Any topic", "query": "any", "rationale": "test"}]},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_empty,
        clock=fake_clock,
    )
    req_empty = run_intake(
        brief="Answer general questions.",
        inventory=inv_empty,
        llm_client=client,
        auto=True,
    )
    assert any("zero readable" in a.lower() for a in req_empty.assumptions)

    empty_idx = RAGIndex.from_directory(empty_dir, embeddings=FakeEmbeddings(dim=8))
    ground_file = tmp_path / "abort_groundability.json"
    with pytest.raises(AllTopicsUngroundedError):
        run_groundability(
            brief="Answer general questions.",
            requirements=req_empty,
            rag_index=empty_idx,
            llm_client=client,
            out_path=ground_file,
        )
    # groundability.json must still be written before aborting
    assert ground_file.is_file()

    # 3. Low similarity + LLM verdict "yes" -> partial (signals disagree)
    doc_dir = tmp_path / "one_doc"
    doc_dir.mkdir()
    (doc_dir / "doc.txt").write_text("Observatory schedule.", encoding="utf-8")

    class _ZeroSim:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [0.0, 1.0]

    idx_low = RAGIndex.from_directory(doc_dir, embeddings=_ZeroSim())
    fake_disagree = FakeLLM(
        responses=[
            {"topics": [{"name": "Schedule", "query": "schedule", "rationale": "test"}]},
            {"verdict": "yes", "quoted_evidence": "Observatory schedule.", "explanation": "LLM optimistic"},
        ]
    )
    client_d = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_disagree,
        clock=fake_clock,
    )
    _, rep_disagree = run_groundability(
        brief="Schedule",
        requirements=req_empty,
        rag_index=idx_low,
        llm_client=client_d,
        similarity_threshold=0.74,
    )
    assert rep_disagree.topics[0].status == "partial"

    # 4. CLI approval edit retry & quit abort path
    inv_one = build_inventory(doc_dir)
    edited_json = json.dumps(_sample_requirements(tone="Edited via CLI"))
    inputs_edit = iter(["e", "{not valid json", "e", edited_json])
    fake_cli = FakeLLM(responses=[{"questions": []}, _sample_requirements()])
    client_cli = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_cli,
        clock=fake_clock,
    )
    edited_req = run_intake(
        brief="Test CLI approval.",
        inventory=inv_one,
        llm_client=client_cli,
        auto=True,
        approve=True,
        input_fn=lambda _: next(inputs_edit),
    )
    assert edited_req.tone == "Edited via CLI"

    fake_quit = FakeLLM(responses=[{"questions": []}, _sample_requirements()])
    client_quit = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_quit,
        clock=fake_clock,
    )
    with pytest.raises(IntakeAbortedError):
        run_intake(
            brief="Test CLI quit.",
            inventory=inv_one,
            llm_client=client_quit,
            auto=True,
            approve=True,
            input_fn=lambda _: "q",
        )

