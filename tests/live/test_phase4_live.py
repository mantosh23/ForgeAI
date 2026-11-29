"""Phase 4 live smoke test: generate agents for two domains and run 2 questions each."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex, build_inventory
from forgeai.runner import load_agent_definition, run_agent
from forgeai.stages.generator import generate_agent, validate_system_prompt_structure
from forgeai.stages.groundability import run_groundability
from forgeai.stages.intake import run_intake


@pytest.mark.live
def test_phase4_live_generate_and_run_two_domains(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    config = ForgeConfig.from_env(cache_dir=tmp_path / "live_cache", bypass_cache=True)
    client = LLMClient(config=config)

    # Domain 1: Observatory + CSV catalog (expects csv_lookup / calculator eligible, NO weather)
    inv1 = build_inventory(fixtures_dir)
    brief1 = (
        "Build a technical assistant for observatory researchers to look up telescope "
        "booking policies, calibration intervals, and catalog equipment prices/quantities "
        "and calculate order totals."
    )
    req1 = run_intake(brief=brief1, inventory=inv1, llm_client=client, auto=True)
    idx1 = RAGIndex.from_directory(fixtures_dir, embeddings=client)
    req1, _ = run_groundability(
        brief=brief1, requirements=req1, rag_index=idx1, llm_client=client
    )
    yaml1 = tmp_path / "agent1_v0.yaml"
    agent1 = generate_agent(
        brief=brief1,
        requirements=req1,
        inventory=inv1,
        llm_client=client,
        out_path=yaml1,
    )
    assert "weather" not in agent1.tools
    assert "csv_lookup" in agent1.tools
    assert (
        validate_system_prompt_structure(
            agent1.system_prompt,
            requirements=req1,
            tools=agent1.tools,
            refusal_format=agent1.output_contract.refusal_format,
        )
        == []
    )
    loaded1 = load_agent_definition(yaml1)
    r1_ans = run_agent(
        loaded1,
        "How many days in advance can telescope slots be reserved?",
        rag_index=idx1,
        docs_dir=fixtures_dir,
        llm_client=client,
        config=config,
    )
    assert r1_ans.contract_violation is False and r1_ans.refused is False
    assert "14" in r1_ans.answer

    r1_ref = run_agent(
        loaded1,
        "What is today's stock price of SpaceX?",
        rag_index=idx1,
        docs_dir=fixtures_dir,
        llm_client=client,
        config=config,
    )
    assert r1_ref.contract_violation is False and r1_ref.refused is True

    # Domain 2: Text-only Botanical Conservatory rules (expects NO tools at all!)
    domain2_dir = tmp_path / "conservatory_docs"
    domain2_dir.mkdir()
    (domain2_dir / "visitor_guide.txt").write_text(
        "Botanical Conservatory Visitor Rules\n"
        "The glasshouse is open Tuesday through Sunday from 09:00 to 17:00.\n"
        "Tripods require a free photography badge issued at the East Reception Desk.\n"
        "Visitors must remain on marked stone pathways at all times.\n",
        encoding="utf-8",
    )
    inv2 = build_inventory(domain2_dir)
    brief2 = (
        "Create a polite visitor information assistant for the botanical conservatory "
        "covering opening hours, tripod photography rules, and walkway rules."
    )
    req2 = run_intake(brief=brief2, inventory=inv2, llm_client=client, auto=True)
    idx2 = RAGIndex.from_directory(domain2_dir, embeddings=client)
    req2, _ = run_groundability(
        brief=brief2, requirements=req2, rag_index=idx2, llm_client=client
    )
    yaml2 = tmp_path / "agent2_v0.yaml"
    agent2 = generate_agent(
        brief=brief2,
        requirements=req2,
        inventory=inv2,
        llm_client=client,
        out_path=yaml2,
    )
    assert agent2.tools == []
    assert (
        validate_system_prompt_structure(
            agent2.system_prompt,
            requirements=req2,
            tools=agent2.tools,
            refusal_format=agent2.output_contract.refusal_format,
        )
        == []
    )
    loaded2 = load_agent_definition(yaml2)
    r2_ans = run_agent(
        loaded2,
        "Where do visitors get a photography badge for tripods?",
        rag_index=idx2,
        docs_dir=domain2_dir,
        llm_client=client,
        config=config,
    )
    assert r2_ans.contract_violation is False and r2_ans.refused is False
    assert "east reception" in r2_ans.answer.lower()

    r2_ref = run_agent(
        loaded2,
        "What is the Wi-Fi password for the administrative basement?",
        rag_index=idx2,
        docs_dir=domain2_dir,
        llm_client=client,
        config=config,
    )
    assert r2_ref.contract_violation is False and r2_ref.refused is True
