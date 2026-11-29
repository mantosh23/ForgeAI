"""T0-1: Tests for core Pydantic schemas, YAML round-trip, and config invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from forgeai.config import ConfigurationError, ForgeConfig
from forgeai.schemas import (
    AgentDefinition,
    BudgetUsage,
    CaseResult,
    CaseScores,
    Clarification,
    EvalCase,
    EvalValidation,
    IterationChange,
    IterationLog,
    OutputContract,
    Provenance,
    Requirements,
    RetrievalConfig,
    RunState,
    UngroundedTopic,
)


def test_requirements_schema_defaults_and_nested() -> None:
    req = Requirements(
        scope="Answer observatory scheduling questions",
        audience="Visiting astronomers",
        tone="Concise and technical",
        must_answer=["Telescope booking window"],
        must_refuse=["Budget forecasts"],
        ungrounded_topics=[
            UngroundedTopic(topic="Budget forecasts", evidence="No financial docs found")
        ],
        assumptions=["Default timezone is UTC"],
        clarifications=[Clarification(q="Who is the audience?", a="Visiting astronomers")],
    )
    assert req.scope == "Answer observatory scheduling questions"
    assert req.ungrounded_topics[0].topic == "Budget forecasts"
    assert req.clarifications[0].a == "Visiting astronomers"


def test_agent_definition_yaml_round_trip() -> None:
    agent = AgentDefinition(
        name="observatory-helper",
        version="v0",
        system_prompt="You are a grounded assistant.",
        retrieval=RetrievalConfig(
            chunk_size=500,
            chunk_overlap=50,
            top_k=4,
            score_threshold=0.35,
        ),
        tools=["csv_lookup"],
        tool_reasons={"csv_lookup": "Catalog CSV present in docs."},
        output_contract=OutputContract(
            fields=["answer", "sources", "refused", "tool_calls"],
            refusal_format="I cannot answer this based on the provided documents.",
            citation_format="[source: <filename>]",
        ),
        provenance=Provenance(
            requirements_hash="abc123",
            changed_by_iteration=0,
        ),
    )
    yaml_text = agent.to_yaml()
    loaded = AgentDefinition.from_yaml(yaml_text)
    assert loaded == agent


def test_retrieval_config_rejects_invalid_overlap_and_bounds() -> None:
    with pytest.raises(ValidationError):
        RetrievalConfig(chunk_size=200, chunk_overlap=200, top_k=3, score_threshold=0.2)

    with pytest.raises(ValidationError):
        RetrievalConfig(chunk_size=200, chunk_overlap=20, top_k=0, score_threshold=0.2)

    with pytest.raises(ValidationError):
        RetrievalConfig(chunk_size=200, chunk_overlap=20, top_k=3, score_threshold=1.5)


def test_eval_case_and_result_schemas() -> None:
    eval_case = EvalCase(
        id="ec-001",
        category="answerable",
        subtype="single_doc",
        question="How many days in advance can slots be booked?",
        expected_facts=["14 days"],
        expected_sources=["sample_guide.txt"],
        should_refuse=False,
        source_chunk_refs=["sample_guide.txt#c0"],
        validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
    )
    result = CaseResult(
        case_id=eval_case.id,
        answer="Slots can be reserved up to 14 days in advance.",
        cited_sources=["sample_guide.txt"],
        retrieved_chunk_ids=["sample_guide.txt#c0"],
        refused=False,
        tool_calls=[],
        scores=CaseScores(grounded=True, correct=True, refusal_ok=True),
        judged_by="deterministic",
        judge_notes="Exact match on '14 days' and cited source.",
        failure_category=None,
        latency_ms=42.5,
        tokens=120,
    )
    assert result.scores.correct is True

    with pytest.raises(ValidationError):
        EvalCase(
            id="ec-bad",
            category="invalid_bucket",  # type: ignore[arg-type]
            question="?",
            should_refuse=False,
        )


def test_iteration_log_and_run_state() -> None:
    log_entry = IterationLog(
        iteration=1,
        change=IterationChange(type="retrieval", diff="top_k: 2 -> 4"),
        reason="Reduce retrieval misses.",
        failures_addressed=["ec-002"],
        score_before=0.6,
        score_after=0.85,
        rolled_back=False,
        cost={"calls": 10, "tokens": 1200},
    )
    state = RunState(
        run_id="run-001",
        stage="report",
        budget=BudgetUsage(llm_calls=12, total_tokens=1500, elapsed_seconds=4.2),
        logs=[log_entry],
    )
    assert state.logs[0].score_after > state.logs[0].score_before


def test_config_enforces_distinct_judge_and_agent_models() -> None:
    with pytest.raises(ConfigurationError):
        ForgeConfig(
            google_api_key="test-key",
            generator_model="model-a",
            agent_model="model-same",
            judge_model="model-same",
            embedding_model="embed-a",
        )


def test_config_from_env_validation_and_safe_dict(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GOOGLE_API_KEY=your-google-api-key-here\n", encoding="utf-8")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FORGEAI_PROVIDER", raising=False)
    with pytest.raises(ConfigurationError):
        ForgeConfig.from_env(env_path=env_file, require_api_key=True)

    monkeypatch.setenv("FORGEAI_RPM", "not-an-int")
    with pytest.raises(ConfigurationError):
        ForgeConfig.from_env(
            env_path=env_file,
            require_api_key=False,
            generator_model="g",
            agent_model="a",
            judge_model="j",
            embedding_model="e",
        )
    monkeypatch.delenv("FORGEAI_RPM", raising=False)

    cfg = ForgeConfig(
        google_api_key="secret-test-value-1234",
        generator_model="g",
        agent_model="a",
        judge_model="j",
        embedding_model="e",
    )
    assert "secret-test-value" not in repr(cfg)
    assert cfg.to_safe_dict()["google_api_key"] == "***"

