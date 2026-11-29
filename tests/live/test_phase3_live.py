"""Phase 3 live smoke tests: two distinct domains, one with an unsupported topic."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex, build_inventory
from forgeai.stages.groundability import run_groundability
from forgeai.stages.intake import run_intake


@pytest.mark.live
def test_phase3_live_two_domains_with_unsupported_topic(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    config = ForgeConfig.from_env(cache_dir=tmp_path / "live_cache", bypass_cache=True)
    client = LLMClient(config=config)

    # Domain 1: Observatory fixtures + deliberately unsupported cafeteria/parking topic
    inv1 = build_inventory(fixtures_dir)
    brief1 = (
        "Build a helpful assistant for visiting observatory researchers to look up "
        "telescope booking limits, calibration notes, equipment catalog prices, and "
        "also provide the live monthly cafeteria meal menu and parking fees."
    )
    req1 = run_intake(
        brief=brief1,
        inventory=inv1,
        llm_client=client,
        auto=True,
        out_path=tmp_path / "req1.json",
    )
    assert len(req1.clarifications) <= 5
    idx1 = RAGIndex.from_directory(fixtures_dir, embeddings=client)
    updated1, report1 = run_groundability(
        brief=brief1,
        requirements=req1,
        rag_index=idx1,
        llm_client=client,
        out_path=tmp_path / "ground1.json",
    )
    assert any(t.status == "supported" for t in report1.topics)
    assert any(t.status == "ungrounded" for t in report1.topics)
    assert len(updated1.ungrounded_topics) >= 1

    # Domain 2: Completely different domain (Botanical Conservatory visitor rules)
    domain2_dir = tmp_path / "botanical_docs"
    domain2_dir.mkdir()
    (domain2_dir / "conservatory_hours.txt").write_text(
        "Greenhouse Conservatory Hours and Rules\n"
        "The conservatory opens Tuesday through Sunday from 09:00 to 17:00.\n"
        "Visitors must stay on paved walkways and must not touch rare orchids.\n"
        "Guided tours depart from the North Glass Atrium at 11:00 and 14:00.\n",
        encoding="utf-8",
    )
    inv2 = build_inventory(domain2_dir)
    brief2 = (
        "Build a friendly visitor guide for the botanical conservatory covering "
        "opening hours, guided tour departure times, and plant walkway rules."
    )
    req2 = run_intake(
        brief=brief2,
        inventory=inv2,
        llm_client=client,
        auto=True,
        out_path=tmp_path / "req2.json",
    )
    assert len(req2.clarifications) <= 5
    idx2 = RAGIndex.from_directory(domain2_dir, embeddings=client)
    updated2, report2 = run_groundability(
        brief=brief2,
        requirements=req2,
        rag_index=idx2,
        llm_client=client,
        out_path=tmp_path / "ground2.json",
    )
    assert any(t.status == "supported" for t in report2.topics)
    assert updated2.ungrounded_topics == []
