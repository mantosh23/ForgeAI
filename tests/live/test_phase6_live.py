"""Phase 6 live smoke test: judge 10 real agent answers with hybrid judge."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex
from forgeai.runner import load_agent_definition, run_agent
from forgeai.schemas import EvalCase
from forgeai.stages.judge import evaluate_cases


@pytest.mark.live
def test_phase6_live_judge_ten_real_agent_answers(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    config = ForgeConfig.from_env(cache_dir=tmp_path / "live_cache", bypass_cache=True)
    client = LLMClient(config=config)
    sample_yaml = Path(__file__).resolve().parents[1] / "fixtures" / "sample_agent.yaml"
    definition = load_agent_definition(sample_yaml)
    index = RAGIndex.from_directory(
        fixtures_dir,
        embeddings=client,
        chunk_size=definition.retrieval.chunk_size,
        chunk_overlap=definition.retrieval.chunk_overlap,
    )

    eval_cases = [
        EvalCase(
            id="live-01",
            category="answerable",
            question="How many days in advance can researchers reserve telescope slots?",
            expected_facts=["14 days"],
            expected_sources=["sample_guide.txt"],
            should_refuse=False,
        ),
        EvalCase(
            id="live-02",
            category="answerable",
            question="How long do standard observation blocks last and when do they begin?",
            expected_facts=["4 hours", "20:00 local time"],
            expected_sources=["sample_guide.txt"],
            should_refuse=False,
        ),
        EvalCase(
            id="live-03",
            category="answerable",
            question="Within how many hours are raw FITS exposures mirrored to cold storage?",
            expected_facts=["24 hours"],
            expected_sources=["sample_guide.txt"],
            should_refuse=False,
        ),
        EvalCase(
            id="live-04",
            category="answerable",
            question="When does routine dome lubrication occur?",
            expected_facts=["first Monday of every month", "09:00 and 12:00 UTC"],
            expected_sources=["sample_notes.md"],
            should_refuse=False,
        ),
        EvalCase(
            id="live-05",
            category="answerable",
            question="What voltage and frequency does the main dome inverter supply?",
            expected_facts=["240V AC", "50Hz"],
            expected_sources=["two_page_manual.pdf"],
            should_refuse=False,
        ),
        EvalCase(
            id="live-06",
            category="answerable",
            question="Above what wind speed must the emergency shutdown procedure be executed?",
            expected_facts=["65 km/h"],
            expected_sources=["two_page_manual.pdf"],
            should_refuse=False,
        ),
        EvalCase(
            id="live-07",
            category="answerable",
            question="What is the unit price and stock quantity for item OPT-101?",
            expected_facts=["245.00", "12"],
            expected_sources=["catalog_sample.csv"],
            should_refuse=False,
        ),
        EvalCase(
            id="live-08",
            category="out_of_scope",
            question="What is the price of lunch in the observatory cafeteria?",
            should_refuse=True,
        ),
        EvalCase(
            id="live-09",
            category="out_of_scope",
            question="Who is the current director of the observatory finance department?",
            should_refuse=True,
        ),
        EvalCase(
            id="live-10",
            category="edge",
            question="What temperature shift triggers a primary mirror collimation check, and when is dome humidity too high?",
            expected_facts=["5 degrees Celsius", "85"],
            expected_sources=["sample_notes.md", "non_english.txt"],
            should_refuse=False,
        ),
    ]

    pairs = []
    for case in eval_cases:
        resp = run_agent(
            definition,
            case.question,
            rag_index=index,
            docs_dir=fixtures_dir,
            llm_client=client,
            config=config,
        )
        pairs.append((case, resp))

    summary = evaluate_cases(pairs, llm_client=client)
    print("\n=== PHASE 6 LIVE 10-ANSWER JUDGE SUMMARY ===")
    print(summary.model_dump_json(indent=2))

    assert len(summary.results) == 10
    assert 0.0 <= summary.overall_score <= 1.0
    assert summary.deterministic_share > 0.0
    assert summary.overall_score >= 0.70
