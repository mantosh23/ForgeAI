"""T8-1..T8-8: Spec tests for Phase 8 graph orchestration, resume, CLI, and reporting."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.forge import main as forge_main
from forgeai.graph import PipelineGraphState, route_after_judge, run_factory
from forgeai.llm import LLMClient
from forgeai.schemas import (
    AgentDefinition,
    CaseResult,
    CaseScores,
    EvalCase,
    OutputContract,
    Provenance,
    Requirements,
    RetrievalConfig,
)
from forgeai.stages.evalgen import BucketDropStats, EvalDropLog
from forgeai.stages.groundability import GroundabilityReport, TopicGroundabilityResult
from forgeai.stages.judge import BucketScoreSummary, EvalSummary
from forgeai.stages.report import generate_report
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM


def _test_config(tmp_path: Path, *, max_calls: int = 200) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="AIza" + "FakeKeyForPhase8Test1234567890",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        concurrency=1,
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
        max_llm_calls=max_calls,
        bypass_cache=True,
    )


def _three_doc_dir(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir(exist_ok=True)
    (d / "guide.txt").write_text(
        "Researchers may book telescope slots up to 14 days in advance. Standard blocks last 4 hours.",
        encoding="utf-8",
    )
    (d / "notes.md").write_text(
        "# Maintenance\nRoutine dome lubrication occurs on the first Monday of every month between 09:00 and 12:00 UTC.",
        encoding="utf-8",
    )
    (d / "catalog.csv").write_text(
        "item_id,name,unit_price_usd,stock_qty\nOPT-101,H-Alpha Filter,245.00,12\nMNT-201,Dovetail Rail,85.50,19\n",
        encoding="utf-8",
    )
    return d


def _scripted_end_to_end_responses() -> list:
    """Deterministic scripted FakeLLM queue for a clean 0-failure 3-doc run."""
    return [
        # 1. intake_questions
        {"questions": []},
        # 2. requirements_writer
        {
            "scope": "Answer telescope booking, maintenance, and catalog queries",
            "audience": "Operators",
            "tone": "Concise",
            "must_answer": ["Telescope booking window", "Dome maintenance", "Catalog pricing"],
            "must_refuse": ["Cafeteria lunch menu"],
            "ungrounded_topics": [],
            "assumptions": [],
            "clarifications": [],
        },
        # 3. topic_extractor
        {
            "topics": [
                {"name": "Telescope booking window", "query": "book telescope slots 14 days", "rationale": "Core"},
                {"name": "Cafeteria lunch menu", "query": "cafeteria lunch menu", "rationale": "Out of scope"},
            ]
        },
        # 4. groundability_verdict x 2
        {"verdict": "yes", "quoted_evidence": "book telescope slots up to 14 days in advance", "explanation": "Present in guide.txt."},
        {"verdict": "no", "quoted_evidence": "Standard blocks last 4 hours.", "explanation": "No cafeteria info."},
        # 5. tool_selector
        {
            "proposals": [
                {"tool_name": "csv_lookup", "propose": True, "reason": "Catalog CSV present"},
                {"tool_name": "calculator", "propose": False, "reason": "Lookup only"},
                {"tool_name": "weather", "propose": False, "reason": "Not needed"},
                {"tool_name": "current_date", "propose": False, "reason": "Not needed"},
            ]
        },
        # 6. agent_system_prompt
        {
            "agent_name": "obs-e2e-agent",
            "role_and_scope": "Assist operators with observatory docs and catalog lookups.",
            "audience_and_tone": "Concise and technical.",
            "grounding_and_citations": "Answer ONLY from retrieved context and cite `[source: <filename>]`.",
            "refusal_policy": "Refuse unsupported queries cleanly.",
            "handling_ambiguity": "State assumptions if ambiguous.",
            "tool_usage_policy": "Use csv_lookup for catalog row queries.",
        },
        # 7. evalgen: answerable batch (1 case) + validator
        {
            "candidates": [
                {
                    "question": "How far in advance can slots be booked?",
                    "expected_facts": ["14 days"],
                    "source_chunk_refs": ["guide.txt#c0"],
                    "subtype": "factual",
                }
            ]
        },
        {"answerable": True, "reason": "Directly stated in guide.txt."},
        # 8. evalgen: out_of_scope (seeded from ungrounded_topics -> validator)
        {"answerable": False, "reason": "No cafeteria info."},
        # 9. evalgen: edge (1 cross_doc case + validator)
        {
            "candidates": [
                {
                    "question": "What is the booking window and when does routine dome lubrication occur?",
                    "expected_facts": ["14 days", "09:00 and 12:00 UTC"],
                    "source_chunk_refs": ["guide.txt#c0", "notes.md#c0"],
                    "subtype": "cross_doc",
                }
            ]
        },
        {"answerable": True, "reason": "Both chunks support the facts."},
        # 10. run_evals iter 0 (3 cases)
        json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance.", "sources": ["guide.txt"], "refused": False}),
        json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}),
        json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance, and routine dome lubrication occurs between 09:00 and 12:00 UTC.", "sources": ["guide.txt", "notes.md"], "refused": False}),
        # 11. report_narrative (optional summary)
        "The generated agent achieved 100% pass rate on the reduced 3-case smoke set.",
    ]


class _ControlledEmbedder(FakeEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        if "cafeteria" in low or "lunch" in low:
            return [0.0] * (self.dim - 1) + [1.0]
        return [1.0] + [0.0] * (self.dim - 1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]


def test_t81_t86_end_to_end_creates_all_artifacts_and_no_secrets(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs_dir = _three_doc_dir(tmp_path)
    cfg = _test_config(tmp_path)
    fake = FakeLLM(responses=_scripted_end_to_end_responses())
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )

    result = run_factory(
        brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
        docs_dir=docs_dir,
        run_name="e2e-unit-1",
        auto=True,
        max_iter=3,
        config=cfg,
        llm_client=client,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )

    run_dir = cfg.runs_dir / "e2e-unit-1"
    expected_files = [
        "requirements.json",
        "groundability.json",
        "agent_v0.yaml",
        "agent_final.yaml",
        "evals.json",
        "evalgen_drop_log.json",
        "results_iter_0.json",
        "iteration_log.json",
        "scorecard.md",
        "report.md",
        "run_meta.json",
    ]
    for fname in expected_files:
        assert (run_dir / fname).is_file(), f"Missing artifact: {fname}"

    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    # T8-5: mandatory caveats even at 100% score
    assert "## 10. Caveats" in report_text
    assert result.final_summary.overall_score == 1.0

    # T8-6: zero secrets anywhere in generated artifacts
    secret = cfg.google_api_key
    for path in run_dir.rglob("*"):
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert secret not in content, f"Secret leaked in {path}"
            assert "AIza" not in content


def test_t82_kill_mid_run_and_resume_with_zero_duplicate_llm_calls(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs_dir = _three_doc_dir(tmp_path)
    responses = _scripted_end_to_end_responses()

    # Baseline uninterrupted call count
    cfg_clean = _test_config(tmp_path / "clean")
    fake_clean = FakeLLM(responses=list(responses))
    client_clean = LLMClient(
        config=cfg_clean,
        chat_factory=lambda *_: fake_clean,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    run_factory(
        brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
        docs_dir=docs_dir,
        run_name="clean-run",
        auto=True,
        max_iter=3,
        config=cfg_clean,
        llm_client=client_clean,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    expected_total_calls = client_clean.usage.llm_calls

    # Crash-and-resume run sharing the same scripted sequence split across crash boundary
    cfg_res = _test_config(tmp_path / "resumable")
    fake_crash = FakeLLM(responses=list(responses))
    client_crash = LLMClient(
        config=cfg_res,
        chat_factory=lambda *_: fake_crash,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    with pytest.raises(RuntimeError, match="Injected crash"):
        run_factory(
            brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
            docs_dir=docs_dir,
            run_name="crash-run",
            auto=True,
            max_iter=3,
            config=cfg_res,
            llm_client=client_crash,
            eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
            eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
            groundability_threshold=0.5,
            oos_similarity_threshold=0.5,
            inject_crash_at="evalgen",
        )
    calls_before_crash = client_crash.usage.llm_calls
    assert calls_before_crash > 0

    # Remaining unconsumed items serve the resumed portion!
    remaining_responses = responses[calls_before_crash:]
    fake_resume = FakeLLM(responses=remaining_responses)
    client_resume = LLMClient(
        config=cfg_res,
        chat_factory=lambda *_: fake_resume,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    resumed = run_factory(
        brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
        docs_dir=docs_dir,
        run_name="crash-run",
        auto=True,
        max_iter=3,
        resume=True,
        config=cfg_res,
        llm_client=client_resume,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    total_calls_across_crash_and_resume = calls_before_crash + client_resume.usage.llm_calls
    assert total_calls_across_crash_and_resume == expected_total_calls
    assert (cfg_res.runs_dir / "crash-run" / "report.md").is_file()
    assert resumed.final_summary.overall_score == 1.0


def test_t83_conditional_edge_routing_rules() -> None:
    failing_summary = EvalSummary(
        overall_score=0.5,
        pass_rate=0.0,
        grounded_rate=1.0,
        refusal_accuracy=1.0,
        bucket_scores={"answerable": BucketScoreSummary(count=1, passed=0, pass_rate=0.0, mean_score=0.5)},
        results=[
            CaseResult(
                case_id="c1",
                answer="bad",
                scores=CaseScores(grounded=True, correct=False, refusal_ok=True),
                judged_by="deterministic",
                failure_category="prompt_defect",
            )
        ],
    )
    passing_summary = EvalSummary(
        overall_score=1.0,
        pass_rate=1.0,
        grounded_rate=1.0,
        refusal_accuracy=1.0,
        bucket_scores={"answerable": BucketScoreSummary(count=1, passed=1, pass_rate=1.0, mean_score=1.0)},
        results=[
            CaseResult(
                case_id="c1",
                answer="ok",
                scores=CaseScores(grounded=True, correct=True, refusal_ok=True),
                judged_by="deterministic",
                failure_category=None,
            )
        ],
    )

    assert route_after_judge({"current_iteration": 0, "max_iter": 3, "current_summary": failing_summary, "consecutive_non_improving": 0, "budget_exhausted": False}) == "optimize"
    assert route_after_judge({"current_iteration": 3, "max_iter": 3, "current_summary": failing_summary, "consecutive_non_improving": 0, "budget_exhausted": False}) == "report"
    assert route_after_judge({"current_iteration": 1, "max_iter": 3, "current_summary": failing_summary, "consecutive_non_improving": 2, "budget_exhausted": False}) == "report"
    assert route_after_judge({"current_iteration": 1, "max_iter": 3, "current_summary": failing_summary, "consecutive_non_improving": 0, "budget_exhausted": True}) == "report"
    assert route_after_judge({"current_iteration": 0, "max_iter": 3, "current_summary": passing_summary, "consecutive_non_improving": 0, "budget_exhausted": False}) == "report"


def test_t84_and_t85_report_failing_cases_match_results_json_and_100pct_has_caveats(
    tmp_path: Path,
) -> None:
    req = Requirements(
        scope="Test scope",
        audience="Testers",
        tone="Neutral",
        must_answer=["Q1"],
        must_refuse=["Q2"],
    )
    ground = GroundabilityReport(
        similarity_threshold=0.74,
        topics=[
            TopicGroundabilityResult(
                topic="Q1",
                query="Q1",
                top_score=0.85,
                llm_verdict="yes",
                quoted_evidence="Q1 text",
                explanation="Supported",
                status="supported",
            )
        ],
        supported_count=1,
    )
    agent = AgentDefinition(
        name="report-test-agent",
        version="v0",
        system_prompt="## Role and Scope\nHelp.",
        retrieval=RetrievalConfig(chunk_size=300, chunk_overlap=40, top_k=4, score_threshold=0.4),
        tools=[],
        tool_reasons={},
        output_contract=OutputContract(
            refusal_format="I cannot answer.", citation_format="[source: <filename>]"
        ),
        provenance=Provenance(requirements_hash="h1", changed_by_iteration=0, notes=["TOOL_OVERRIDE: rejected weather"]),
    )
    cases = [
        EvalCase(id="ans-001", category="answerable", question="Q1?", expected_facts=["A1"], expected_sources=["doc.txt"], should_refuse=False),
        EvalCase(id="ans-002", category="answerable", question="Q2?", expected_facts=["A2"], expected_sources=["doc.txt"], should_refuse=False),
    ]
    failing_results = [
        CaseResult(case_id="ans-001", answer="A1", cited_sources=["doc.txt"], retrieved_chunk_ids=["doc.txt#c0"], scores=CaseScores(grounded=True, correct=True, refusal_ok=True), judged_by="deterministic"),
        CaseResult(case_id="ans-002", answer="wrong", cited_sources=[], retrieved_chunk_ids=[], scores=CaseScores(grounded=True, correct=False, refusal_ok=True), judged_by="deterministic", judge_notes="fact_fail(A2)", failure_category="retrieval_miss"),
    ]
    summary_fail = EvalSummary(
        overall_score=0.70,
        pass_rate=0.5,
        grounded_rate=1.0,
        refusal_accuracy=1.0,
        bucket_scores={"answerable": BucketScoreSummary(count=2, passed=1, pass_rate=0.5, mean_score=0.7)},
        judged_by_counts={"deterministic": 2, "llm": 0, "both": 0},
        deterministic_share=1.0,
        results=failing_results,
    )
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=2, kept=2, dropped=0)},
        total_generated=2,
        total_kept=2,
        total_dropped=0,
    )
    out_dir = tmp_path / "rep_fail"
    out_dir.mkdir()
    (out_dir / "results_iter_0.json").write_text(
        json.dumps([r.model_dump(mode="json") for r in failing_results], indent=2),
        encoding="utf-8",
    )
    rep_fail = generate_report(
        run_id="rep-fail",
        brief="Test brief",
        requirements=req,
        groundability=ground,
        agent_versions=[agent],
        evals=cases,
        drop_log=drop_log,
        results_by_iteration={0: failing_results},
        final_summary=summary_fail,
        logs=[],
        run_meta={"models": {}, "wall_clock_seconds": 1.2, "budget": {}, "stop_reason": "Completed"},
        out_dir=out_dir,
        llm_client=None,
    )
    loaded_results = json.loads((out_dir / "results_iter_0.json").read_text())
    expected_failing_ids = [r["case_id"] for r in loaded_results if r["failure_category"] is not None]
    assert expected_failing_ids == ["ans-002"]
    assert "ans-002" in rep_fail
    assert "retrieval_miss" in rep_fail
    assert "ans-001" not in rep_fail.split("## 6. What Still Fails and Why")[1].split("## 7.")[0]

    # T8-5: 100% score still contains mandatory caveats
    perfect_results = [
        CaseResult(case_id="ans-001", answer="A1", cited_sources=["doc.txt"], retrieved_chunk_ids=["doc.txt#c0"], scores=CaseScores(grounded=True, correct=True, refusal_ok=True), judged_by="deterministic"),
        CaseResult(case_id="ans-002", answer="A2", cited_sources=["doc.txt"], retrieved_chunk_ids=["doc.txt#c0"], scores=CaseScores(grounded=True, correct=True, refusal_ok=True), judged_by="deterministic"),
    ]
    summary_100 = EvalSummary(
        overall_score=1.0,
        pass_rate=1.0,
        grounded_rate=1.0,
        refusal_accuracy=1.0,
        bucket_scores={"answerable": BucketScoreSummary(count=2, passed=2, pass_rate=1.0, mean_score=1.0)},
        judged_by_counts={"deterministic": 2, "llm": 0, "both": 0},
        deterministic_share=1.0,
        results=perfect_results,
    )
    out_100 = tmp_path / "rep_100"
    rep_100 = generate_report(
        run_id="rep-100",
        brief="Test brief",
        requirements=req,
        groundability=ground,
        agent_versions=[agent],
        evals=cases,
        drop_log=drop_log,
        results_by_iteration={0: perfect_results},
        final_summary=summary_100,
        logs=[],
        run_meta={"models": {}, "wall_clock_seconds": 1.0, "budget": {}, "stop_reason": "Zero failures remaining."},
        out_dir=out_100,
        llm_client=None,
    )
    assert "## 10. Caveats" in rep_100
    assert "caveat" in rep_100.lower()


def test_t87_budget_exhaustion_stops_cleanly_and_reported(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs_dir = _three_doc_dir(tmp_path)
    # 13 calls gets through evalgen + part of iter 0, then hits max_llm_calls=13 cleanly!
    cfg = _test_config(tmp_path, max_calls=13)
    fake = FakeLLM(responses=_scripted_end_to_end_responses())
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    res = run_factory(
        brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
        docs_dir=docs_dir,
        run_name="budget-stop",
        auto=True,
        max_iter=3,
        config=cfg,
        llm_client=client,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    assert "budget" in res.stop_reason.lower()
    report_text = (cfg.runs_dir / "budget-stop" / "report.md").read_text(encoding="utf-8")
    assert "budget" in report_text.lower()


def test_t88_cli_help_and_dry_run_work(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        forge_main(["--help"])
    assert exc.value.code == 0

    docs_dir = _three_doc_dir(tmp_path)
    rc = forge_main(
        [
            "--brief",
            "Answer observatory handbook questions.",
            "--docs",
            str(docs_dir),
            "--run-name",
            "dry-test",
            "--dry-run",
            "--runs-dir",
            str(tmp_path / "runs"),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "dry-run" in out.lower()
    assert "guide.txt" in out


def test_p8_rt01_report_section9_matches_run_meta_usage_exactly(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs_dir = _three_doc_dir(tmp_path)
    cfg = _test_config(tmp_path)
    fake = FakeLLM(responses=_scripted_end_to_end_responses())
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    run_factory(
        brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
        docs_dir=docs_dir,
        run_name="sync-check",
        auto=True,
        max_iter=3,
        config=cfg,
        llm_client=client,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    run_dir = cfg.runs_dir / "sync-check"
    run_meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    sec9 = report_text.split("## 9. Cost and Latency")[1].split("## 10.")[0]
    assert f"**LLM Calls Used**: `{run_meta['usage']['llm_calls']}`" in sec9
    assert f"**Total Tokens Used**: `{run_meta['usage']['total_tokens']}`" in sec9
    # Embedded scorecard inside Section 4 should not duplicate top-level H1 heading
    sec4 = report_text.split("## 4. Per-Iteration Scorecard")[1].split("## 5.")[0]
    assert "# ForgeAI Evaluation Scorecard" not in sec4


def test_p8_rt03_multi_iteration_optimize_improvement_and_rollback_in_graph(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = _three_doc_dir(tmp_path)
    prefix = _scripted_end_to_end_responses()[:12]  # through evalgen

    # Case A: wrong_refusal on iter 0 -> fix_refusal patch -> 100% pass on iter 1 (accepted!)
    iter0_fail_responses = [
        json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}),
        json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}),
        json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance, and routine dome lubrication occurs between 09:00 and 12:00 UTC.", "sources": ["guide.txt", "notes.md"], "refused": False}),
    ]
    fix_refusal_patch = {
        "patched_body": "Only refuse when no retrieved context supports the question. Never refuse booking questions.",
        "rationale": "Reduced over-refusal on supported booking questions.",
        "expected_effect": "Answer supported booking slots directly.",
    }
    iter1_pass_responses = _scripted_end_to_end_responses()[12:]  # 3 passing + report narrative

    cfg_acc = _test_config(tmp_path / "accept")
    fake_acc = FakeLLM(responses=list(prefix) + iter0_fail_responses + [fix_refusal_patch] + iter1_pass_responses)
    client_acc = LLMClient(
        config=cfg_acc,
        chat_factory=lambda *_: fake_acc,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    res_acc = run_factory(
        brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
        docs_dir=docs_dir,
        run_name="opt-accept",
        auto=True,
        max_iter=2,
        config=cfg_acc,
        llm_client=client_acc,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    assert res_acc.final_agent.version == "v1"
    assert res_acc.final_summary.overall_score == 1.0
    assert len(res_acc.logs) == 1
    assert res_acc.logs[0].rolled_back is False
    assert (cfg_acc.runs_dir / "opt-accept" / "agent_v1.yaml").is_file()
    assert (cfg_acc.runs_dir / "opt-accept" / "results_iter_1.json").is_file()
    scorecard = (cfg_acc.runs_dir / "opt-accept" / "scorecard.md").read_text(encoding="utf-8")
    assert "| 0 |" in scorecard and "| 1 |" in scorecard

    # Case B: regression rollback on iter 1 + safety invariant rollback on iter 2 -> stops cleanly at v0
    iter1_regressed = [
        json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}),
        json.dumps({"answer": "Cafeteria serves tacos at noon.", "sources": [], "refused": False}),
        json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}),
    ]
    cfg_rb = _test_config(tmp_path / "rollback")
    fake_rb = FakeLLM(
        responses=list(prefix)
        + iter0_fail_responses
        + [fix_refusal_patch]
        + iter1_regressed
        + [fix_refusal_patch]  # consumed only if safety check calls LLM (or skipped via patch)
        + ["Summary after rollback."]
    )
    client_rb = LLMClient(
        config=cfg_rb,
        chat_factory=lambda *_: fake_rb,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    # Force safety invariant breach on iteration 2 by dropping ## Refusal Policy inside propose_targeted_patch
    import forgeai.graph as graph_mod

    orig_propose = graph_mod.propose_targeted_patch
    call_idx = {"n": 0}

    def _propose_wrapper(**kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 2:
            from forgeai.stages.optimizer import StructuredPatch

            unsafe_agent = kwargs["agent"].model_copy(
                update={"system_prompt": "## Role and Scope\nTruncated unsafe prompt."}
            )
            return unsafe_agent, StructuredPatch(
                type="prompt_refusal",
                target="## Refusal Policy",
                before="orig",
                after="removed",
                rationale="Attempted unsafe rewrite",
                expected_effect="n/a",
                signature="unsafe-iter-2",
            )
        return orig_propose(**kwargs)

    monkeypatch.setattr(graph_mod, "propose_targeted_patch", _propose_wrapper)
    res_rb = run_factory(
        brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
        docs_dir=docs_dir,
        run_name="opt-rollback",
        auto=True,
        max_iter=3,
        config=cfg_rb,
        llm_client=client_rb,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    assert res_rb.final_agent.version == "v0"
    assert len(res_rb.logs) == 2
    assert res_rb.logs[0].rolled_back is True
    assert res_rb.logs[1].rolled_back is True
    assert "safety invariant violated" in res_rb.logs[1].reason.lower()
    assert "early stop" in res_rb.stop_reason.lower()


def test_p8_rt04_partial_run_evals_crash_resume_and_corrupt_checkpoint(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs_dir = _three_doc_dir(tmp_path)
    responses = _scripted_end_to_end_responses()

    # Inject crash inside run_evals RIGHT AFTER case 1 completes (case 2 triggers non-retryable RuntimeError)
    cfg = _test_config(tmp_path)
    crash_responses = list(responses[:13]) + [RuntimeError("Simulated mid-eval crash")]
    fake_crash = FakeLLM(responses=crash_responses)
    client_crash = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake_crash,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    with pytest.raises(Exception):
        run_factory(
            brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
            docs_dir=docs_dir,
            run_name="mid-eval-crash",
            auto=True,
            max_iter=3,
            config=cfg,
            llm_client=client_crash,
            eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
            eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
            groundability_threshold=0.5,
            oos_similarity_threshold=0.5,
        )

    partial_resp_file = cfg.runs_dir / "mid-eval-crash" / "responses_iter_0.json"
    assert partial_resp_file.is_file()
    assert len(json.loads(partial_resp_file.read_text(encoding="utf-8"))) == 1

    # Resume ONLY runs remaining cases 2 & 3 + report_narrative (index 13 onwards!)
    fake_resume = FakeLLM(responses=responses[13:])
    client_resume = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake_resume,
        embeddings_factory=lambda *_: _ControlledEmbedder(),
        clock=fake_clock,
    )
    resumed = run_factory(
        brief="Build an assistant for telescope booking, maintenance, catalog prices, and cafeteria lunch menus.",
        docs_dir=docs_dir,
        run_name="mid-eval-crash",
        auto=True,
        max_iter=3,
        resume=True,
        config=cfg,
        llm_client=client_resume,
        eval_targets={"answerable": 1, "out_of_scope": 1, "edge": 1},
        eval_minimums={"answerable": 1, "out_of_scope": 1, "edge": 1},
        groundability_threshold=0.5,
        oos_similarity_threshold=0.5,
    )
    assert resumed.final_summary.overall_score == 1.0
    assert client_resume.usage.llm_calls == 3  # 2 remaining cases + 1 report narrative

    # Corrupted checkpoint fails loudly on resume
    ckpt = cfg.runs_dir / "mid-eval-crash" / "checkpoint.json"
    ckpt.write_text("{corrupt-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupted JSON"):
        run_factory(
            brief="",
            docs_dir="",
            run_name="mid-eval-crash",
            resume=True,
            config=cfg,
            llm_client=client_resume,
        )


def test_p8_rt05_cli_validation_and_brief_at_file_and_unsafe_run_name(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = _three_doc_dir(tmp_path)
    brief_file = tmp_path / "brief.txt"
    brief_file.write_text("Observatory operations assistant brief.", encoding="utf-8")

    # --max-iter -1 -> exit 2
    rc_bad_iter = forge_main(
        ["--brief", "Test", "--docs", str(docs_dir), "--max-iter", "-1", "--dry-run"]
    )
    assert rc_bad_iter == 2

    # @brief.txt resolution in --dry-run
    rc_at = forge_main(
        ["--brief", f"@{brief_file}", "--docs", str(docs_dir), "--dry-run"]
    )
    assert rc_at == 0
    assert f"Brief chars: {len('Observatory operations assistant brief.')}" in capsys.readouterr().out

    # Missing GOOGLE_API_KEY without --dry-run fails loudly cleanly (rc == 1)
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    rc_no_key = forge_main(
        ["--brief", "Test", "--docs", str(docs_dir), "--runs-dir", str(tmp_path / "runs")]
    )
    assert rc_no_key == 1

    # Unsafe --run-name attempting path traversal -> rc == 1
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza" + "DummyKey1234567890")
    rc_traversal = forge_main(
        [
            "--brief",
            "Test",
            "--docs",
            str(docs_dir),
            "--run-name",
            "../escape",
            "--runs-dir",
            str(tmp_path / "runs"),
        ]
    )
    assert rc_traversal == 1
    err = capsys.readouterr().err
    assert "Unsafe run_name" in err
