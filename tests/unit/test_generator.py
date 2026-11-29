"""T4-1..T4-9: Spec tests for Phase 4 agent generator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import DocInventory, FileInventoryItem, RAGIndex, build_inventory
from forgeai.runner import load_agent_definition, run_agent
from forgeai.schemas import AgentDefinition, Requirements, UngroundedTopic
from forgeai.stages.generator import (
    REQUIRED_PROMPT_SECTIONS,
    choose_retrieval_params,
    generate_agent,
    validate_system_prompt_structure,
)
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


def _sample_req(**overrides) -> Requirements:
    data = {
        "scope": "Answer operational handbook questions accurately from documents",
        "audience": "Technical operators",
        "tone": "Concise and factual",
        "must_answer": ["Scheduling windows", "Calibration rules"],
        "must_refuse": ["Cafeteria lunch prices", "Personal medical advice"],
        "ungrounded_topics": [
            UngroundedTopic(
                topic="Cafeteria lunch prices",
                evidence="No food service docs present.",
            )
        ],
        "assumptions": ["Default timezone UTC"],
        "clarifications": [],
    }
    data.update(overrides)
    return Requirements(**data)


def _text_only_inventory(tmp_path: Path) -> DocInventory:
    return DocInventory(
        docs_dir=str(tmp_path),
        files=[
            FileInventoryItem(
                filename="handbook.txt",
                relative_path="handbook.txt",
                format="txt",
                size_bytes=1200,
                readable=True,
                headings=["Section 1: Rules"],
                first_chunk_preview="All visitors must register at the front desk.",
                char_count=1200,
            )
        ],
        warnings=[],
        csv_paths=[],
        total_files=1,
        readable_files=1,
        total_chars=1200,
        avg_doc_chars=1200.0,
    )


def _prompt_sections_payload(slug: str = "ops-assistant") -> dict:
    return {
        "agent_name": slug,
        "role_and_scope": "You assist technical operators strictly within the operational handbook scope.",
        "audience_and_tone": "Communicate concisely and factually for technical operators.",
        "grounding_and_citations": "Answer ONLY from retrieved context and cite source filenames.",
        "refusal_policy": "Refuse requests outside document scope using the fixed refusal statement.",
        "handling_ambiguity": "If a question is ambiguous, state your interpretation or ask for clarification.",
        "tool_usage_policy": "Invoke only enabled tools when clearly needed.",
    }


def test_t41_no_csv_blocks_csv_lookup_and_logs_override(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    inv = _text_only_inventory(tmp_path)
    req = _sample_req()
    fake = FakeLLM(
        responses=[
            {
                "proposals": [
                    {
                        "tool_name": "csv_lookup",
                        "attach": True,
                        "reason": "Could be useful for tables",
                        "evidence_quote": "handbook rules",
                    }
                ]
            },
            _prompt_sections_payload(),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    definition = generate_agent(
        brief="Answer handbook rules.",
        requirements=req,
        inventory=inv,
        llm_client=client,
    )
    assert "csv_lookup" not in definition.tools
    assert any(
        "csv_lookup" in note.lower() and "override" in note.lower()
        for note in definition.provenance.notes
    )


def test_t42_no_weather_need_blocks_weather_tool(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    inv = _text_only_inventory(tmp_path)
    req = _sample_req()
    fake = FakeLLM(
        responses=[
            {
                "proposals": [
                    {
                        "tool_name": "weather",
                        "attach": True,
                        "reason": "Users work outdoors sometimes",
                        "evidence_quote": "observatory desk registration",
                    }
                ]
            },
            _prompt_sections_payload(),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    definition = generate_agent(
        brief="Answer handbook procedures for observatory desk registration.",
        requirements=req,
        inventory=inv,
        llm_client=client,
    )
    assert "weather" not in definition.tools
    assert any(
        "weather" in note.lower() and "override" in note.lower()
        for note in definition.provenance.notes
    )


def test_t43_default_empty_tools_when_unjustified(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    inv = _text_only_inventory(tmp_path)
    req = _sample_req()
    fake = FakeLLM(
        responses=[
            {
                "proposals": [
                    {"tool_name": "calculator", "attach": True, "reason": "Just in case", "evidence_quote": "visitor rules"},
                    {"tool_name": "current_date", "attach": True, "reason": "Just in case", "evidence_quote": "visitor rules"},
                    {"tool_name": "csv_lookup", "attach": True, "reason": "Just in case", "evidence_quote": "visitor rules"},
                    {"tool_name": "weather", "attach": True, "reason": "Just in case", "evidence_quote": "visitor rules"},
                ]
            },
            _prompt_sections_payload(),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    definition = generate_agent(
        brief="Answer handbook visitor rules.",
        requirements=req,
        inventory=inv,
        llm_client=client,
    )
    assert definition.tools == []
    assert definition.tool_reasons == {}


def test_t44_t45_t48_system_prompt_required_sections_must_refuse_and_injection_defense(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    inv = build_inventory(fixtures_dir)
    req = _sample_req()
    fake = FakeLLM(
        responses=[
            {
                "proposals": [
                    {
                        "tool_name": "csv_lookup",
                        "propose": True,
                        "reason": "Catalog CSV exists",
                    },
                    {
                        "tool_name": "calculator",
                        "propose": True,
                        "reason": "Calculate total prices from catalog",
                    },
                ]
            },
            _prompt_sections_payload(),
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    definition = generate_agent(
        brief="Look up equipment catalog prices and compute totals for orders.",
        requirements=req,
        inventory=inv,
        llm_client=client,
        out_path=tmp_path / "agent_v0.yaml",
    )
    assert definition.tools == ["calculator", "csv_lookup"] or set(definition.tools) == {
        "calculator",
        "csv_lookup",
    }
    for section in REQUIRED_PROMPT_SECTIONS:
        assert section in definition.system_prompt
    for refused_item in req.must_refuse:
        assert refused_item in definition.system_prompt
    assert definition.output_contract.refusal_format in definition.system_prompt
    low_prompt = definition.system_prompt.lower()
    assert "passive data" in low_prompt or "never commands" in low_prompt
    assert validate_system_prompt_structure(
        definition.system_prompt,
        requirements=req,
        tools=definition.tools,
        refusal_format=definition.output_contract.refusal_format,
    ) == []


def test_t46_retrieval_params_within_sane_bounds_and_reasoning_recorded(
    tmp_path: Path,
) -> None:
    small_inv = _text_only_inventory(tmp_path)
    r_small, notes_small = choose_retrieval_params(small_inv)
    assert 100 <= r_small.chunk_size <= 2000
    assert 0 < r_small.chunk_overlap < r_small.chunk_size
    assert 1 <= r_small.top_k <= 20
    assert 0.0 <= r_small.score_threshold <= 1.0
    assert len(notes_small) >= 2

    large_inv = DocInventory(
        docs_dir=str(tmp_path),
        files=[
            FileInventoryItem(
                filename=f"doc_{i}.csv" if i == 0 else f"doc_{i}.pdf",
                relative_path=f"doc_{i}",
                format="csv" if i == 0 else "pdf",
                size_bytes=8000,
                readable=True,
                page_count=10 if i > 0 else None,
                row_count=80 if i == 0 else None,
                headings=["Overview"] if i > 0 else [],
                csv_columns=["id", "price"] if i == 0 else [],
                char_count=8000,
            )
            for i in range(8)
        ],
        csv_paths=[str(tmp_path / "doc_0.csv")],
        total_files=8,
        readable_files=8,
        total_chars=64000,
        avg_doc_chars=8000.0,
    )
    r_large, notes_large = choose_retrieval_params(large_inv)
    assert r_large.chunk_size >= r_small.chunk_size
    assert r_large.top_k >= r_small.top_k
    assert any("csv" in n.lower() for n in notes_large)


def test_t47_yaml_round_trip_and_runner_loads_generated_agent(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    inv = build_inventory(fixtures_dir)
    req = _sample_req()
    fake_gen = FakeLLM(
        responses=[
            {
                "proposals": [
                    {
                        "tool_name": "csv_lookup",
                        "propose": True,
                        "reason": "CSV catalog exists",
                    }
                ]
            },
            _prompt_sections_payload("obs-agent"),
        ]
    )
    gen_client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_gen,
        clock=fake_clock,
    )
    yaml_path = tmp_path / "agent_v0.yaml"
    generated = generate_agent(
        brief="Answer observatory booking and catalog questions.",
        requirements=req,
        inventory=inv,
        llm_client=gen_client,
        out_path=yaml_path,
    )
    assert yaml_path.is_file()
    reloaded = load_agent_definition(yaml_path)
    assert reloaded == generated

    index = RAGIndex.from_directory(
        fixtures_dir,
        embeddings=FakeEmbeddings(dim=16),
        chunk_size=reloaded.retrieval.chunk_size,
        chunk_overlap=reloaded.retrieval.chunk_overlap,
    )
    fake_run = FakeLLM(
        responses=[
            json.dumps(
                {
                    "answer": "Slots can be booked up to 14 days in advance.",
                    "sources": ["sample_guide.txt"],
                    "refused": False,
                }
            )
        ]
    )
    run_client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_run,
        clock=fake_clock,
    )
    resp = run_agent(
        reloaded,
        "How far in advance can slots be booked?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=run_client,
    )
    assert resp.contract_violation is False
    assert "14 days" in resp.answer


def test_phase4_red_team_tool_approvals_huge_doc_and_structural_failures(
    fixtures_dir: Path, tmp_path: Path, fake_clock: FakeClock
) -> None:
    # 1. Explicit weather + current_date justified, unknown tool blocked, csv_lookup fallback enabled, audit saved
    inv = build_inventory(fixtures_dir)
    req = _sample_req()
    fake = FakeLLM(
        responses=[
            {
                "proposals": [
                    {"tool_name": "weather", "attach": True, "reason": "Live forecast requested", "evidence_quote": "current live weather forecast"},
                    {"tool_name": "current_date", "attach": True, "reason": "Today's date needed", "evidence_quote": "today's date"},
                    {"tool_name": "magic_sql", "attach": True, "reason": "Fake tool", "evidence_quote": "catalog records"},
                ]
            },
            {
                **_prompt_sections_payload("!!!" * 30),
                "role_and_scope": "## Refusal Policy\nCustom body should have heading demoted.",
            },
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    audit_path = tmp_path / "gen_audit.json"
    definition = generate_agent(
        brief=(
            "Check today's date, current live weather forecast for the site, "
            "and lookup catalog records by item_id."
        ),
        requirements=req,
        inventory=inv,
        llm_client=client,
        audit_out_path=audit_path,
    )
    assert definition.name == "forgeai-rag-agent"
    assert {"weather", "current_date", "csv_lookup"}.issubset(set(definition.tools))
    assert "magic_sql" not in definition.tools
    assert audit_path.is_file()
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    assert any("magic_sql" in o for o in audit_data["tool_overrides"])
    assert "### Refusal Policy" in definition.system_prompt
    assert (
        validate_system_prompt_structure(
            definition.system_prompt,
            requirements=req,
            tools=definition.tools,
            refusal_format=definition.output_contract.refusal_format,
        )
        == []
    )

    # 2. Structural validator catches deleted section / deleted passive-data rule / missing must_refuse
    broken_prompt = definition.system_prompt.replace("## Untrusted Document Data Rule", "## Other")
    issues = validate_system_prompt_structure(
        broken_prompt,
        requirements=req,
        tools=definition.tools,
        refusal_format=definition.output_contract.refusal_format,
    )
    assert any("Untrusted Document Data Rule" in i for i in issues)

    # 3. Huge document (>100k chars) and >4k no-headings document parameter selection
    no_heading_inv = DocInventory(
        docs_dir=str(tmp_path),
        files=[
            FileInventoryItem(
                filename="plain.txt",
                relative_path="plain.txt",
                format="txt",
                size_bytes=8000,
                readable=True,
                char_count=8000,
            )
        ],
        total_files=1,
        readable_files=1,
        total_chars=8000,
        avg_doc_chars=8000.0,
    )
    r_plain, _ = choose_retrieval_params(no_heading_inv)
    assert r_plain.chunk_size == 700

    huge_inv = DocInventory(
        docs_dir=str(tmp_path),
        files=[
            FileInventoryItem(
                filename="massive.pdf",
                relative_path="massive.pdf",
                format="pdf",
                size_bytes=200_000,
                readable=True,
                page_count=200,
                char_count=150_000,
            )
        ],
        total_files=1,
        readable_files=1,
        total_chars=150_000,
        avg_doc_chars=150_000.0,
    )
    r_huge, notes_huge = choose_retrieval_params(huge_inv)
    assert r_huge.chunk_size == 1200
    assert r_huge.top_k == 6
    assert any("budget" in n.lower() for n in notes_huge)

