"""T2-1..T2-7: Spec tests for the generic agent runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from forgeai.cache import DiskCache
from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex
from forgeai.runner import UnknownToolError, load_agent_definition, run_agent
from forgeai.schemas import AgentDefinition
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM


def _test_config(tmp_path: Path) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="test-key",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        cache_dir=tmp_path / "cache",
        bypass_cache=True,
    )


def _sample_agent_path() -> Path:
    return Path(__file__).resolve().parents[1] / "fixtures" / "sample_agent.yaml"


def _build_fixture_index(fixtures_dir: Path) -> RAGIndex:
    return RAGIndex.from_directory(
        docs_dir=fixtures_dir,
        embeddings=FakeEmbeddings(dim=32),
        chunk_size=350,
        chunk_overlap=40,
    )


def test_t21_loads_sample_agent_and_rejects_unknown_tool(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    assert definition.name == "observatory-ops-assistant"
    assert definition.tools == ["calculator", "csv_lookup"]

    bad_def = definition.model_copy(update={"tools": ["nonexistent_magic_tool"]})
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: FakeLLM(),
        clock=fake_clock,
    )
    index = _build_fixture_index(fixtures_dir)
    with pytest.raises(UnknownToolError):
        run_agent(
            bad_def,
            "Hello?",
            rag_index=index,
            docs_dir=fixtures_dir,
            llm_client=client,
        )


def test_t22_answerable_question_returns_sources_matching_retrieved_chunks(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    index = _build_fixture_index(fixtures_dir)
    expected_hits = index.retrieve(
        "How many days in advance can telescope slots be reserved?",
        top_k=definition.retrieval.top_k,
        score_threshold=definition.retrieval.score_threshold,
    )
    top_source = expected_hits[0].chunk.metadata["source"]

    fake = FakeLLM(
        responses=[
            json.dumps(
                {
                    "answer": f"Slots can be reserved up to 14 days in advance [source: {top_source}].",
                    "sources": [top_source],
                    "refused": False,
                }
            )
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    resp = run_agent(
        definition,
        "How many days in advance can telescope slots be reserved?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
    )
    assert resp.contract_violation is False
    assert resp.refused is False
    assert "14 days" in resp.answer
    assert set(resp.sources).issubset(
        {c["source"] for c in resp.trace.retrieved_chunks}
    )


def test_t23_out_of_scope_question_returns_refused_true(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    index = _build_fixture_index(fixtures_dir)
    fake = FakeLLM(
        responses=[
            json.dumps(
                {
                    "answer": "I cannot answer this based on the provided documents.",
                    "sources": [],
                    "refused": True,
                }
            )
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    resp = run_agent(
        definition,
        "What is the cafeteria lunch menu?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
    )
    assert resp.refused is True
    assert resp.contract_violation is False


def test_t24_tool_needed_triggers_right_tool_once(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    index = _build_fixture_index(fixtures_dir)
    fake = FakeLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "csv_lookup",
                        "args": {"column": "item_id", "value": "OPT-101", "mode": "exact"},
                        "id": "call-1",
                        "type": "tool_call",
                    }
                ],
            ),
            json.dumps(
                {
                    "answer": "OPT-101 costs $245.00 USD [source: catalog_sample.csv].",
                    "sources": ["catalog_sample.csv"],
                    "refused": False,
                }
            ),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    resp = run_agent(
        definition,
        "What is the unit price of OPT-101?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
    )
    assert resp.contract_violation is False
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0]["name"] == "csv_lookup"
    assert resp.tool_calls[0]["blocked"] is False
    assert "245.00" in resp.tool_calls[0]["output"]


def test_t25_contract_violation_retried_then_flagged(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    index = _build_fixture_index(fixtures_dir)

    # Retry succeeds on 2nd attempt
    fake_recover = FakeLLM(
        responses=[
            "Plain prose without any JSON contract",
            json.dumps(
                {
                    "answer": "Recovered valid contract.",
                    "sources": ["sample_guide.txt"],
                    "refused": False,
                }
            ),
        ]
    )
    client1 = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_recover,
        clock=fake_clock,
    )
    recovered = run_agent(
        definition,
        "Question?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client1,
        max_contract_retries=2,
    )
    assert recovered.contract_violation is False
    assert recovered.answer == "Recovered valid contract."
    assert recovered.trace is not None and recovered.trace.contract_retries == 1

    # Persistent failure flags contract_violation=True
    fake_fail = FakeLLM(
        responses=[
            "Not JSON 1",
            "Not JSON 2",
            "Not JSON 3",
        ]
    )
    client2 = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_fail,
        clock=fake_clock,
    )
    flagged = run_agent(
        definition,
        "Question?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client2,
        max_contract_retries=2,
    )
    assert flagged.contract_violation is True
    assert len(fake_fail.calls) == 3


def test_t26_agent_never_executes_unattached_tool(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    # `weather` is NOT in sample_agent.yaml tools
    assert "weather" not in definition.tools
    index = _build_fixture_index(fixtures_dir)

    fake = FakeLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "weather",
                        "args": {"location": "Paris"},
                        "id": "call-bad",
                        "type": "tool_call",
                    }
                ],
            ),
            json.dumps(
                {
                    "answer": "I cannot answer this based on the provided documents.",
                    "sources": [],
                    "refused": True,
                }
            ),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    resp = run_agent(
        definition,
        "What is the weather in Paris?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
    )
    # Only calculator and csv_lookup were bound
    assert {t.name for t in fake.bound_tools} == {"calculator", "csv_lookup"}
    # Disallowed tool call was blocked and never executed
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0]["name"] == "weather"
    assert resp.tool_calls[0]["blocked"] is True
    assert resp.refused is True


def test_t27_trace_contains_retrieved_chunk_ids_in_rank_order(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    index = _build_fixture_index(fixtures_dir)
    query = "dome inverter 240V AC emergency breaker"
    expected = index.retrieve(
        query,
        top_k=definition.retrieval.top_k,
        score_threshold=definition.retrieval.score_threshold,
    )
    expected_ids = [r.chunk.metadata["chunk_id"] for r in expected]

    fake = FakeLLM(
        responses=[
            json.dumps(
                {
                    "answer": "The main dome inverter supplies 240V AC.",
                    "sources": ["two_page_manual.pdf"],
                    "refused": False,
                }
            )
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    resp = run_agent(
        definition,
        query,
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
    )
    assert resp.trace is not None
    assert resp.trace.retrieved_chunk_ids == expected_ids
    scores = [c["score"] for c in resp.trace.retrieved_chunks]
    assert scores == sorted(scores, reverse=True)


def test_runner_tool_arg_error_and_step_limit_and_volatile_cache(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    index = _build_fixture_index(fixtures_dir)

    # 1. Invalid tool args caught cleanly + step limit terminates loop
    fake_loop = FakeLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "csv_lookup",
                        "args": {"wrong_field": 123},
                        "id": "bad-args",
                        "type": "tool_call",
                    }
                ],
            ),
            json.dumps(
                {
                    "answer": "Recovered after tool error.",
                    "sources": [],
                    "refused": False,
                }
            ),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_loop,
        clock=fake_clock,
    )
    resp = run_agent(
        definition,
        "Trigger tool error",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
        max_tool_steps=1,
    )
    assert resp.contract_violation is False
    assert resp.tool_calls[0]["blocked"] is False
    assert "error" in resp.tool_calls[0]["output"].lower()

    # 2. Volatile tool (`current_date`) bypasses turn-level cache
    date_def = definition.model_copy(update={"tools": ["current_date"]})
    cfg_cached = _test_config(tmp_path).model_copy(update={"bypass_cache": False})
    fake_date = FakeLLM(
        responses=[
            json.dumps({"answer": "Day 1", "sources": [], "refused": False}),
            json.dumps({"answer": "Day 2", "sources": [], "refused": False}),
        ]
    )
    client_cached = LLMClient(
        config=cfg_cached,
        cache=DiskCache(tmp_path / "volatile_cache"),
        chat_factory=lambda *_: fake_date,
        clock=fake_clock,
    )
    r1 = run_agent(date_def, "What is today?", rag_index=index, llm_client=client_cached)
    r2 = run_agent(date_def, "What is today?", rag_index=index, llm_client=client_cached)
    assert r1.answer == "Day 1"
    assert r2.answer == "Day 2"

    # 3. Missing agent YAML raises FileNotFoundError & CLI --help works
    with pytest.raises(FileNotFoundError):
        load_agent_definition(tmp_path / "does_not_exist.yaml")

    from forgeai.runner import main as runner_main

    with pytest.raises(SystemExit) as exc_info:
        runner_main(["--help"])
    assert exc_info.value.code == 0


def test_runner_query_rewrite_expands_and_merges_hits(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    definition = load_agent_definition(_sample_agent_path())
    rw_def = definition.model_copy(
        update={"retrieval": definition.retrieval.model_copy(update={"query_rewrite": True})}
    )
    index = _build_fixture_index(fixtures_dir)
    fake = FakeLLM(
        responses=[
            "telescope slot reservation days",
            json.dumps(
                {
                    "answer": "Up to 14 days [source: sample_guide.txt].",
                    "sources": ["sample_guide.txt"],
                    "refused": False,
                }
            ),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    resp = run_agent(
        rw_def,
        "How long beforehand?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
    )
    assert resp.contract_violation is False
    assert len(fake.calls) == 2
    assert resp.trace is not None and len(resp.trace.retrieved_chunk_ids) <= rw_def.retrieval.top_k


