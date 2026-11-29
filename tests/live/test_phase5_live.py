"""Phase 5 live smoke test: generate >= 20 validated evals on real fixtures and log 6 samples."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex, build_inventory
from forgeai.stages.evalgen import fact_in_chunk, generate_evals
from forgeai.stages.groundability import run_groundability
from forgeai.stages.intake import run_intake


@pytest.mark.live
def test_phase5_live_eval_generation_on_fixtures(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    config = ForgeConfig.from_env(cache_dir=tmp_path / "live_cache", bypass_cache=True)
    client = LLMClient(config=config)

    inv = build_inventory(fixtures_dir)
    brief = (
        "Build a technical assistant for observatory operators covering telescope slot "
        "reservations, optical alignment, dome maintenance windows, emergency power/shutdown "
        "procedures, equipment catalog pricing, and also answer cafeteria meal menus."
    )
    req = run_intake(brief=brief, inventory=inv, llm_client=client, auto=True)
    idx = RAGIndex.from_directory(
        fixtures_dir, embeddings=client, chunk_size=450, chunk_overlap=45
    )
    req, _ = run_groundability(
        brief=brief, requirements=req, rag_index=idx, llm_client=client
    )

    evals_path = tmp_path / "evals.json"
    drop_path = tmp_path / "evalgen_drop_log.json"
    result = generate_evals(
        brief=brief,
        requirements=req,
        rag_index=idx,
        llm_client=client,
        evals_out_path=evals_path,
        drop_log_out_path=drop_path,
        strict_minimums=True,
    )

    assert len(result.cases) >= 20
    by_cat = {"answerable": 0, "out_of_scope": 0, "edge": 0}
    chunks_by_id = {c.metadata["chunk_id"]: c for c in idx.chunks}
    for case in result.cases:
        by_cat[case.category] += 1
        if not case.should_refuse:
            combined_chunk = "\n".join(
                chunks_by_id[cid].page_content for cid in case.source_chunk_refs
            )
            assert len(case.expected_facts) >= 1
            for fact in case.expected_facts:
                ok, reason = fact_in_chunk(fact, combined_chunk)
                assert ok, f"Invalid fact {fact!r} in {case.id}: {reason}"

    assert by_cat["answerable"] >= 10
    assert by_cat["out_of_scope"] >= 4
    assert by_cat["edge"] >= 3

    rng = random.Random(42)
    sample = rng.sample(result.cases, min(6, len(result.cases)))
    print("\n=== SAMPLE_6_EVAL_CASES_FOR_DEV_LOG ===")
    print(json.dumps([c.model_dump(mode="json") for c in sample], indent=2, ensure_ascii=False))
    print("=== DROP_LOG_SUMMARY ===")
    print(result.drop_log.model_dump_json(indent=2))
