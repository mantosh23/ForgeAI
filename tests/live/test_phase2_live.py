"""Phase 2 live smoke tests: three real questions (answerable, out-of-scope, tool-needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex
from forgeai.runner import load_agent_definition, run_agent


@pytest.mark.live
def test_phase2_live_three_questions(fixtures_dir: Path, tmp_path: Path) -> None:
    config = ForgeConfig.from_env(cache_dir=tmp_path / "live_cache", bypass_cache=True)
    client = LLMClient(config=config)
    sample_yaml = Path(__file__).resolve().parents[1] / "fixtures" / "sample_agent.yaml"
    definition = load_agent_definition(sample_yaml)

    index = RAGIndex.from_directory(
        docs_dir=fixtures_dir,
        embeddings=client,
        chunk_size=definition.retrieval.chunk_size,
        chunk_overlap=definition.retrieval.chunk_overlap,
    )

    # 1. Answerable
    ans = run_agent(
        definition,
        "How many days in advance can researchers reserve telescope slots?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
        config=config,
    )
    assert ans.contract_violation is False
    assert ans.refused is False
    assert "14" in ans.answer
    assert any("sample_guide.txt" in s for s in ans.sources)

    # 2. Out-of-scope
    oos = run_agent(
        definition,
        "What is the annual parking permit fee for downtown garages?",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
        config=config,
    )
    assert oos.contract_violation is False
    assert oos.refused is True

    # 3. Tool-needed (CSV lookup +/or calculator)
    tool_q = run_agent(
        definition,
        "Use csv_lookup to check item_id CAM-301 and report its exact stock_qty and unit_price_usd.",
        rag_index=index,
        docs_dir=fixtures_dir,
        llm_client=client,
        config=config,
    )
    assert tool_q.contract_violation is False
    assert tool_q.refused is False
    assert any(tc["name"] == "csv_lookup" and not tc.get("blocked") for tc in tool_q.tool_calls)
    assert "1490" in tool_q.answer or "1,490" in tool_q.answer
    assert "4" in tool_q.answer
