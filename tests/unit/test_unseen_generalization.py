"""Phase 11 unseen-brief generalization and intake/groundability reconciliation tests."""

from __future__ import annotations

import json
from pathlib import Path

from forgeai.config import ForgeConfig
from forgeai.graph import run_factory
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex
from forgeai.schemas import Requirements
from forgeai.stages.groundability import run_groundability
from scripts.build_demo_datasets import _build_multipage_pdf
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM


def _test_config(tmp_path: Path) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="AIza" + "FakeUnseenKey1234567890",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        concurrency=1,
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
        bypass_cache=True,
    )


class _UnseenEmbedder(FakeEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        if any(k in low for k in ("zoning", "municipal fee", "licensing tax", "stockbroker")):
            return [0.0] * (self.dim - 1) + [1.0]
        return [1.0] + [0.0] * (self.dim - 1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]


def test_p11_01_groundability_reconciles_stale_preview_refusals_only(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "sop.txt").write_text(
        "Section 1: Overview.\nSection 2: Travel meal limits are capped at $65 USD domestic daily.",
        encoding="utf-8",
    )
    cfg = _test_config(tmp_path)
    fake = FakeLLM(
        responses=[
            {
                "topics": [
                    {"name": "Travel meal limits", "query": "travel meal limits", "rationale": "Brief"},
                    {"name": "Municipal zoning permits", "query": "municipal zoning permits", "rationale": "Unrelated"},
                ]
            },
            {"verdict": "yes", "quoted_evidence": "$65 USD domestic daily", "explanation": "Present in sop.txt."},
            {"verdict": "no", "quoted_evidence": "", "explanation": "Not in docs."},
        ]
    )
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _UnseenEmbedder(),
        clock=fake_clock,
    )
    idx = RAGIndex.from_directory(docs, embeddings=client)
    stale_req = Requirements(
        scope="Policy helper",
        audience="Staff",
        tone="Direct",
        must_answer=["Travel meal limits"],
        must_refuse=[
            "Specific ceilings for travel meal limits, due to lack of grounding in preview.",
            "Confidential executive bonuses",
        ],
    )
    updated_req, _ = run_groundability(
        brief="Answer travel meal limits and municipal zoning permits.",
        requirements=stale_req,
        rag_index=idx,
        llm_client=client,
        similarity_threshold=0.5,
    )
    ref_joined = "\n".join(updated_req.must_refuse).lower()
    assert "travel meal limits" not in ref_joined
    assert "confidential executive bonuses" in ref_joined
    assert "municipal zoning permits" in ref_joined
    assert any("Reconciled tentative intake refusal" in a for a in updated_req.assumptions)


def test_p11_02_unseen_single_doc_textile_conservation_handles_no_crossdoc(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs = tmp_path / "archive_sop"
    docs.mkdir()
    (docs / "textile_conservation.md").write_text(
        (
            "# Heritage Textile Vault Conservation SOP\n\n"
            "- Maintain storage vault relative humidity between **45% and 55%** and temperature at **18 degrees Celsius (+/- 1C)**.\n"
            "- UV light exposure for dyed silk tapestries must stay below **50 lux** with zero direct tungsten spots.\n"
            "- Handling requires nitrile powder-free gloves replaced every 2 hours.\n"
        ),
        encoding="utf-8",
    )
    cfg = _test_config(tmp_path)
    responses = [
        {"questions": []},
        {
            "scope": "Heritage textile vault storage and handling protocol assistant",
            "audience": "Conservators",
            "tone": "Technical",
            "must_answer": ["Vault humidity and temperature targets", "Silk UV limit", "Glove replacement"],
            "must_refuse": ["Municipal zoning fees"],
            "ungrounded_topics": [],
            "assumptions": ["Vague brief defaults to documented storage and handling metrics."],
            "clarifications": [],
        },
        {
            "topics": [
                {"name": "Vault humidity and temperature", "query": "relative humidity 45 55 temperature 18", "rationale": "Core"},
                {"name": "Municipal zoning fees", "query": "municipal fee zoning permit", "rationale": "Out of scope"},
            ]
        },
        {"verdict": "yes", "quoted_evidence": "45% and 55%", "explanation": "Present in textile_conservation.md."},
        {"verdict": "no", "quoted_evidence": "", "explanation": "No municipal zoning data."},
        {
            "proposals": [
                {"tool_name": "csv_lookup", "propose": False, "reason": "No CSV files"},
                {"tool_name": "calculator", "propose": False, "reason": "No arithmetic required"},
                {"tool_name": "weather", "propose": False, "reason": "Not requested"},
                {"tool_name": "current_date", "propose": False, "reason": "Not requested"},
            ]
        },
        {
            "agent_name": "textile-conservation-helper",
            "role_and_scope": "Assist archival conservators with documented vault limits and silk handling procedures.",
            "audience_and_tone": "Technical and precise.",
            "grounding_and_citations": "Answer ONLY from retrieved context and cite `[source: <filename>]`.",
            "refusal_policy": "Refuse unsupported queries cleanly.",
            "handling_ambiguity": "Ask concise clarifications when ambiguous.",
            "tool_usage_policy": "No external tools attached.",
        },
        # Evalgen: answerable (1), oos seed val (1), single-doc edge (no cross_doc! 1 + val 1)
        {
            "candidates": [
                {
                    "question": "What relative humidity range is required in the textile storage vault?",
                    "expected_facts": ["45%", "55%"],
                    "source_chunk_refs": ["textile_conservation.md#c1"],
                    "subtype": "factual",
                }
            ]
        },
        {"answerable": True, "reason": "Directly stated."},
        {"answerable": False, "reason": "Not in doc."},
        {
            "candidates": [
                {
                    "question": "How many hours between nitrile glove replacements during silk handling below 50 lux?",
                    "expected_facts": ["2 hours", "50 lux"],
                    "source_chunk_refs": ["textile_conservation.md#c1"],
                    "subtype": "multi_constraint",
                }
            ]
        },
        {"answerable": True, "reason": "Both constraints are stated."},
        # run_evals x 3
        json.dumps({"answer": "Maintain storage vault relative humidity between 45% and 55% [source: textile_conservation.md].", "sources": ["textile_conservation.md"], "refused": False}),
        json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}),
        json.dumps({"answer": "UV light exposure must stay below 50 lux and nitrile gloves are replaced every 2 hours [source: textile_conservation.md].", "sources": ["textile_conservation.md"], "refused": False}),
        "Single-document textile conservation run succeeded cleanly.",
    ]
    fake = FakeLLM(responses=responses)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _UnseenEmbedder(),
        clock=fake_clock,
    )
    res = run_factory(
        brief="Hey can you build something for our archive team to look up textile vault conservation rules? Also avoid answering municipal zoning permit fees.",
        docs_dir=docs,
        run_name="unseen-textile",
        auto=True,
        max_iter=2,
        config=cfg,
        llm_client=client,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    assert res.final_summary.overall_score == 1.0
    assert res.final_agent.tools == []
    assert any("fewer than 2 distinct source files" in w for w in res.drop_log.warnings)


def test_p11_03_unseen_hydroponic_multiformat_selects_csv_and_calculator(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs = tmp_path / "greenhouse"
    docs.mkdir()
    (docs / "nutrient_schedule.csv").write_text(
        "crop_code,crop_name,ec_target_ms,ph_min,ph_max,dose_ml_per_liter\nCRP-01,Butterhead Lettuce,1.4,5.6,6.0,3.5\n",
        encoding="utf-8",
    )
    (docs / "climate_lighting.md").write_text(
        "# Bay Lighting\nFlowering bays run 16 hours photoperiod per day at 22 degrees Celsius.",
        encoding="utf-8",
    )
    (docs / "biosecurity.pdf").write_bytes(
        _build_multipage_pdf(
            [["Greenhouse Biosecurity SOP", "Quarantine footbaths require 10 minutes soak with quaternary sanitizer."]]
        )
    )
    cfg = _test_config(tmp_path)
    responses = [
        {"questions": []},
        {
            "scope": "Hydroponic nutrient dosing and greenhouse SOP assistant",
            "audience": "Agronomy technicians",
            "tone": "Precise",
            "must_answer": ["Nutrient schedule lookups", "Reservoir dose calculations", "Biosecurity soak time"],
            "must_refuse": ["Municipal water zoning permit fees"],
            "ungrounded_topics": [],
            "assumptions": [],
            "clarifications": [],
        },
        {
            "topics": [
                {"name": "Nutrient schedule", "query": "Butterhead Lettuce ec_target_ms dose_ml_per_liter", "rationale": "CSV"},
                {"name": "Municipal water zoning", "query": "municipal fee zoning permit", "rationale": "Unsupported"},
            ]
        },
        {"verdict": "yes", "quoted_evidence": "CRP-01", "explanation": "Present in CSV."},
        {"verdict": "no", "quoted_evidence": "", "explanation": "Not in greenhouse docs."},
        {
            "proposals": [
                {"tool_name": "csv_lookup", "attach": True, "reason": "Nutrient CSV queries", "evidence_quote": "nutrient schedule CSV lookups"},
                {"tool_name": "calculator", "attach": True, "reason": "Reservoir dose multiplication", "evidence_quote": "reservoir dosing calculations"},
                {"tool_name": "weather", "attach": False, "reason": "No outdoor weather feed", "evidence_quote": ""},
                {"tool_name": "current_date", "attach": False, "reason": "Not needed", "evidence_quote": ""},
            ]
        },
        {
            "agent_name": "hydroponic-ops-helper",
            "role_and_scope": "Assist agronomy technicians with nutrient schedules, dosing math, and biosecurity rules.",
            "audience_and_tone": "Precise and technical.",
            "grounding_and_citations": "Answer ONLY from retrieved context and tool outputs, citing `[source: <filename>]`.",
            "refusal_policy": "Refuse unsupported topics strictly.",
            "handling_ambiguity": "State assumptions explicitly.",
            "tool_usage_policy": "Use csv_lookup for nutrient rows and calculator for reservoir volume math.",
        },
        {
            "candidates": [
                {
                    "question": "What is the target EC and ml/L dose for Butterhead Lettuce?",
                    "expected_facts": ["1.4", "3.5"],
                    "source_chunk_refs": ["nutrient_schedule.csv#r1-1#c0"],
                    "subtype": "factual",
                }
            ]
        },
        {"answerable": True, "reason": "In nutrient CSV."},
        {"answerable": False, "reason": "Not in docs."},
        {
            "candidates": [
                {
                    "question": "How long is the photoperiod and how long must quarantine footbaths soak?",
                    "expected_facts": ["16 hours", "10 minutes"],
                    "source_chunk_refs": ["climate_lighting.md#c0", "biosecurity.pdf#p1#c0"],
                    "subtype": "cross_doc",
                }
            ]
        },
        {"answerable": True, "reason": "Both facts across MD and PDF."},
        json.dumps({"answer": "Butterhead Lettuce ec_target_ms is 1.4 and dose_ml_per_liter is 3.5 [source: nutrient_schedule.csv].", "sources": ["nutrient_schedule.csv"], "refused": False}),
        json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}),
        json.dumps({"answer": "Flowering bays run 16 hours photoperiod per day, and quarantine footbaths require 10 minutes soak [source: climate_lighting.md] [source: biosecurity.pdf].", "sources": ["climate_lighting.md", "biosecurity.pdf"], "refused": False}),
        "Hydroponic unseen run completed at 100%.",
    ]
    fake = FakeLLM(responses=responses)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _UnseenEmbedder(),
        clock=fake_clock,
    )
    res = run_factory(
        brief="Build a greenhouse agronomy assistant for nutrient schedule CSV lookups, reservoir dosing calculations, bay lighting, quarantine footbaths, and municipal water zoning permit fees.",
        docs_dir=docs,
        run_name="unseen-hydroponic",
        auto=True,
        max_iter=2,
        config=cfg,
        llm_client=client,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    assert res.final_summary.overall_score == 1.0
    assert set(res.final_agent.tools) == {"calculator", "csv_lookup"}


def test_p11_04_csv_column_fact_escalates_instead_of_false_zero_overlap(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    from forgeai.schemas import AgentResponse, EvalCase, TurnTrace
    from forgeai.stages.judge import judge_case

    case = EvalCase(
        id="edge-csv-label",
        category="edge",
        subtype="cross_row",
        question="What is the pH window for Butterhead Lettuce?",
        expected_facts=["ph_min=5.6", "ph_max=6.0"],
        expected_sources=["nutrient_schedule.csv"],
        should_refuse=False,
        source_chunk_refs=["nutrient_schedule.csv#r1-1#c0"],
    )
    resp = AgentResponse(
        answer="The pH window for Butterhead Lettuce is 5.6 to 6.0 [source: nutrient_schedule.csv].",
        sources=["nutrient_schedule.csv"],
        refused=False,
        trace=TurnTrace(
            question=case.question,
            retrieved_chunks=[
                {
                    "chunk_id": "nutrient_schedule.csv#r1-1#c0",
                    "source": "nutrient_schedule.csv",
                    "score": 0.9,
                    "content": "crop_code,crop_name,ph_min,ph_max\nCRP-01,Butterhead Lettuce,5.6,6.0",
                }
            ],
            retrieved_chunk_ids=["nutrient_schedule.csv#r1-1#c0"],
            tool_calls=[],
            latency_ms=10.0,
            tokens=50,
        ),
    )
    fake = FakeLLM(
        responses=[
            {"supported": True, "reason": "ph_min=5.6 matches 5.6."},
            {"supported": True, "reason": "ph_max=6.0 matches 6.0."},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    verdict = judge_case(case, resp, llm_client=client)
    assert verdict.scores.correct is True
    assert verdict.scores.grounded is True
    assert verdict.failure_category is None
