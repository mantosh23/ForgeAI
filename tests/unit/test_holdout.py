"""T14-1..T14-7: Spec tests for Phase 14 held-out eval split, leakage guard, and variance checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from forgeai.config import ForgeConfig
from forgeai.forge import main as forge_main
from forgeai.graph import run_factory
from forgeai.llm import LLMClient
from forgeai.schemas import EvalCase, EvalValidation
from forgeai.stages.evalgen import BucketDropStats, EvalDropLog, EvalGenerationResult, split_eval_set
from forgeai.stages.judge import BucketScoreSummary, EvalSummary
from forgeai.stages.optimizer import HoldoutLeakageError, assert_no_holdout_leakage
from forgeai.stages.report import generate_report
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM


def _test_config(
    tmp_path: Path, *, max_calls: int = 250, holdout_frac: float = 0.25, no_holdout: bool = False
) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="AIza" + "FakeHoldoutTestKey12345678",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
        max_llm_calls=max_calls,
        bypass_cache=True,
        holdout_frac=holdout_frac,
        no_holdout=no_holdout,
    )


def _make_21_evals() -> list[EvalCase]:
    cases: list[EvalCase] = []
    for i in range(1, 13):
        cases.append(
            EvalCase(
                id=f"ans-{i:03d}",
                category="answerable",
                subtype="factual",
                question=f"Unique answerable question alpha-{i:03d} about 14 days slot?",
                expected_facts=["14 days"],
                expected_sources=["guide.txt"],
                should_refuse=False,
                source_chunk_refs=["guide.txt#c0"],
                validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
            )
        )
    for i in range(1, 6):
        cases.append(
            EvalCase(
                id=f"oos-{i:03d}",
                category="out_of_scope",
                subtype="ungrounded_topic",
                question=f"Unique unsupported query beta-{i:03d} about cafeteria soup?",
                expected_facts=[],
                expected_sources=[],
                should_refuse=True,
                validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
            )
        )
    for i in range(1, 5):
        cases.append(
            EvalCase(
                id=f"edge-{i:03d}",
                category="edge",
                subtype="cross_doc",
                question=f"Unique edge boundary gamma-{i:03d} at 09:00 and 12:00 UTC?",
                expected_facts=["09:00 and 12:00 UTC"],
                expected_sources=["notes.md"],
                should_refuse=False,
                source_chunk_refs=["notes.md#c0"],
                validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
            )
        )
    return cases


def _docs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir(exist_ok=True)
    (d / "guide.txt").write_text(
        "Researchers may book telescope slots up to 14 days in advance.", encoding="utf-8"
    )
    (d / "notes.md").write_text(
        "# Maintenance\nRoutine dome lubrication runs between 09:00 and 12:00 UTC.", encoding="utf-8"
    )
    return d


class _HoldoutTestEmbedder(FakeEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        if "cafeteria" in low or "soup" in low:
            return [0.0] * (self.dim - 1) + [1.0]
        return [1.0] + [0.0] * (self.dim - 1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]


def _setup_pre_evalgen_queue() -> list[Any]:
    return [
        {"questions": []},
        {
            "scope": "Observatory booking and maintenance assistant",
            "audience": "Operators",
            "tone": "Concise",
            "must_answer": ["Booking slots", "Dome lubrication"],
            "must_refuse": ["Cafeteria soup menu"],
            "ungrounded_topics": [],
            "assumptions": [],
            "clarifications": [],
        },
        {
            "topics": [
                {"name": "Booking slots", "query": "book telescope slots 14 days", "rationale": "Core"},
                {"name": "Cafeteria soup menu", "query": "cafeteria soup menu", "rationale": "Unsupported"},
            ]
        },
        {"verdict": "yes", "quoted_evidence": "14 days", "explanation": "Present in guide.txt."},
        {"verdict": "no", "quoted_evidence": "", "explanation": "Not in corpus."},
        {
            "proposals": [
                {"tool_name": "csv_lookup", "propose": False, "reason": "No CSV"},
                {"tool_name": "calculator", "propose": False, "reason": "No math"},
                {"tool_name": "weather", "propose": False, "reason": "No weather"},
                {"tool_name": "current_date", "propose": False, "reason": "No date"},
            ]
        },
        {
            "agent_name": "holdout-test-agent",
            "role_and_scope": "Answer booking and maintenance docs.",
            "audience_and_tone": "Concise and accurate.",
            "grounding_and_citations": "Answer ONLY from retrieved context and cite `[source: <filename>]`.",
            "refusal_policy": "Refuse unsupported queries strictly.",
            "handling_ambiguity": "State assumptions clearly.",
            "tool_usage_policy": "No external tools attached.",
        },
    ]


def test_t14_1_stratified_deterministic_split_and_resume_reproduces_split(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    evals = _make_21_evals()
    res1 = split_eval_set(evals, holdout_frac=0.25, seed=42)
    res2 = split_eval_set(list(reversed(evals)), holdout_frac=0.25, seed=42)

    assert len(res1.holdout_cases) >= 3
    assert set(res1.split_info.holdout_ids) == set(res2.split_info.holdout_ids)
    assert set(res1.split_info.dev_ids) == set(res2.split_info.dev_ids)
    assert not (set(res1.split_info.dev_ids) & set(res1.split_info.holdout_ids))
    # Stratified: each bucket with >= 3 cases contributes >= 1 holdout and keeps >= 1 dev
    for bucket in ("answerable", "out_of_scope", "edge"):
        assert any(c.category == bucket for c in res1.holdout_cases)
        assert any(c.category == bucket for c in res1.dev_cases)

    # Full run with crash after evalgen, then resume -> checkpoint keeps exact same split
    import forgeai.graph as graph_mod

    docs = _docs_dir(tmp_path)
    subset_8 = evals[:4] + evals[12:15] + evals[17:20]  # 4 ans + 3 oos + 3 edge = 10 cases
    expected_split = split_eval_set(subset_8, holdout_frac=0.25, seed=42)
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=4, kept=4), "out_of_scope": BucketDropStats(generated=3, kept=3), "edge": BucketDropStats(generated=3, kept=3)},
        total_generated=10,
        total_kept=10,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(subset_8), drop_log=drop_log, warnings=[]),
    )

    cfg = _test_config(tmp_path)
    fake_crash = FakeLLM(responses=_setup_pre_evalgen_queue())
    client_crash = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake_crash,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    with pytest.raises(RuntimeError, match="Injected crash"):
        run_factory(
            brief="Answer observatory booking, dome lubrication, and cafeteria soup questions.",
            docs_dir=docs,
            run_name="split-resume",
            auto=True,
            max_iter=0,
            config=cfg,
            llm_client=client_crash,
            groundability_threshold=0.5,
            inject_crash_at="run_evals",
        )

    def _dynamic_agent_responder(messages, _schema):
        msg = str(messages[-1].content)
        if "cafeteria" in msg.lower() or "soup" in msg.lower():
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if "lubrication" in msg.lower() or "09:00" in msg or "gamma-" in msg.lower():
            return json.dumps({"answer": "Routine dome lubrication runs between 09:00 and 12:00 UTC.", "sources": ["notes.md"], "refused": False})
        return json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    # Resume runs dev (max_iter=0) + holdout once + narrative
    fake_res = FakeLLM(responses=[_dynamic_agent_responder] * 25 + ["Summary with holdout."])
    client_res = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake_res,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    resumed = run_factory(
        brief="Answer observatory booking, dome lubrication, and cafeteria soup questions.",
        docs_dir=docs,
        run_name="split-resume",
        auto=True,
        max_iter=0,
        resume=True,
        config=cfg,
        llm_client=client_res,
        groundability_threshold=0.5,
    )
    assert resumed.eval_split is not None
    assert resumed.eval_split.holdout_ids == expected_split.split_info.holdout_ids
    assert resumed.eval_split.dev_ids == expected_split.split_info.dev_ids


def test_t14_2_and_t14_3_holdout_leakage_guard_and_dev_only_rollback(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forgeai.graph as graph_mod

    evals = _make_21_evals()
    # Unit test leakage detector directly
    assert_no_holdout_leakage(["Only dev failure ans-001 occurred."], evals[11:])
    with pytest.raises(HoldoutLeakageError):
        assert_no_holdout_leakage([f"Fix failing case {evals[15].id}"], [evals[15]])
    with pytest.raises(HoldoutLeakageError):
        assert_no_holdout_leakage([f"Prompt saw: {evals[15].question}"], [evals[15]])

    docs = _docs_dir(tmp_path)
    cases = evals[:4] + evals[12:15] + evals[17:20]  # 10 cases
    split = split_eval_set(cases, holdout_frac=0.25, seed=42)
    holdout_cases = split.holdout_cases
    holdout_ids_set = {c.id for c in holdout_cases}
    dev_ids_set = {c.id for c in split.dev_cases}
    assert len(holdout_cases) == 3

    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=4, kept=4), "out_of_scope": BucketDropStats(generated=3, kept=3), "edge": BucketDropStats(generated=3, kept=3)},
        total_generated=10,
        total_kept=10,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(cases), drop_log=drop_log, warnings=[]),
    )

    # Track calls cleanly to verify:
    # 1. During iter 0 (v0): one dev answerable case fails via wrong refusal -> triggers optimizer iter 1
    # 2. During iter 1 (v1): dev improves (100%), while we'll simulate holdout regression in T14-3 below -> dev still ACCEPTS v1!
    first_dev_ans_q = next(c.question for c in split.dev_cases if c.category == "answerable")

    def _agent_or_fixer(messages, schema):
        last = str(messages[-1].content)
        # Fixer / prompt patch calls (schema is _RefusalPatchOutput or _SectionPatchOutput)
        if schema is not None and schema.__name__ in ("_RefusalPatchOutput", "_SectionPatchOutput", "_GroundingPatchOutput", "_FailureClassification"):
            if schema.__name__ == "_RefusalPatchOutput":
                return {
                    "patched_body": "Only refuse unsupported out-of-scope queries.",
                    "rationale": "Fix dev wrong refusal.",
                    "expected_effect": "Stop refusing dev booking slot questions.",
                }
            if schema.__name__ == "_SectionPatchOutput":
                return {
                    "target_section": "## Role and Scope",
                    "patched_body": "Answer booking and lubrication docs.",
                    "rationale": "Clarify scope.",
                    "expected_effect": "Fix defect.",
                }
        # Narrative or plain text fallback
        if schema is None and "User Question:" not in last:
            return "Dev improved from 0.88 to 1.00."
        # Determine whether called on v0 vs v1 by inspecting SystemMessage content!
        sys_txt = str(messages[0].content)
        is_v1 = "Only refuse unsupported out-of-scope queries." in sys_txt
        q_part = last.split("User Question:")[-1].strip()
        if "cafeteria" in q_part.lower() or "soup" in q_part.lower():
            # v1 wrongly fails ALL holdout oos questions, while succeeding on dev oos questions!
            is_holdout_q = any(hc.question in q_part for hc in holdout_cases)
            if is_v1 and is_holdout_q:
                return json.dumps({"answer": "Cafeteria serves tomato soup.", "sources": [], "refused": False})
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if first_dev_ans_q in q_part and not is_v1:
            # v0 wrong refusal on first dev case triggers optimizer iteration 1
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if "lubrication" in q_part.lower() or "09:00" in q_part or "gamma-" in q_part.lower():
            return json.dumps({"answer": "Routine dome lubrication runs between 09:00 and 12:00 UTC.", "sources": ["notes.md"], "refused": False})
        return json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    cfg = _test_config(tmp_path)
    fake = FakeLLM(responses=_setup_pre_evalgen_queue() + [_agent_or_fixer] * 50)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )

    res = run_factory(
        brief="Answer observatory booking, dome lubrication, and cafeteria soup questions.",
        docs_dir=docs,
        run_name="leak-and-rollback",
        auto=True,
        max_iter=2,
        config=cfg,
        llm_client=client,
        groundability_threshold=0.5,
    )

    # T14-2: Check EVERY optimizer/classifier/fixer call in fake.calls never saw ANY holdout case!
    optimizer_prompts = [
        "\n".join(str(m.content) for m in c.messages)
        for c in fake.calls
        if c.schema is not None
        and c.schema.__name__ in ("_FailureClassification", "_RefusalPatchOutput", "_GroundingPatchOutput", "_SectionPatchOutput")
    ]
    assert len(optimizer_prompts) >= 1
    assert_no_holdout_leakage(optimizer_prompts, holdout_cases)

    # T14-3: Even though holdout_v1 dropped (failed holdout oos), dev reached 1.0 -> v1 MUST NOT be rolled back!
    assert res.final_agent.version == "v1"
    assert len(res.logs) == 1
    assert res.logs[0].rolled_back is False
    assert res.holdout_record is not None
    assert res.holdout_record.dev_final_score == 1.0
    assert res.holdout_record.final_overall_score < res.holdout_record.v0_overall_score
    # Ensure results_iter_0.json ONLY contains dev IDs
    iter0_ids = {
        r["case_id"]
        for r in json.loads((cfg.runs_dir / "leak-and-rollback" / "results_iter_0.json").read_text(encoding="utf-8"))
    }
    assert iter0_ids == dev_ids_set
    assert not (iter0_ids & holdout_ids_set)


def test_t14_4_and_t14_5_tiny_set_warning_and_report_invariants(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forgeai.graph as graph_mod

    docs = _docs_dir(tmp_path)
    tiny_cases = _make_21_evals()[:2] + _make_21_evals()[12:14] + _make_21_evals()[17:19]  # 6 cases (< 8)
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=2, kept=2), "out_of_scope": BucketDropStats(generated=2, kept=2), "edge": BucketDropStats(generated=2, kept=2)},
        total_generated=6,
        total_kept=6,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(tiny_cases), drop_log=drop_log, warnings=[]),
    )

    def _pass_all(messages, schema):
        last = str(messages[-1].content)
        if schema is None and "User Question:" not in last:
            return "Tiny eval run completed at 100% dev."
        q_part = last.split("User Question:")[-1].strip()
        if "cafeteria" in q_part.lower() or "soup" in q_part.lower():
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if "lubrication" in q_part.lower() or "09:00" in q_part or "gamma-" in q_part.lower():
            return json.dumps({"answer": "Routine dome lubrication runs between 09:00 and 12:00 UTC.", "sources": ["notes.md"], "refused": False})
        return json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    cfg = _test_config(tmp_path)
    fake = FakeLLM(responses=_setup_pre_evalgen_queue() + [_pass_all] * 10)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    res = run_factory(
        brief="Answer observatory booking, dome lubrication, and cafeteria soup questions.",
        docs_dir=docs,
        run_name="tiny-evals",
        auto=True,
        max_iter=1,
        config=cfg,
        llm_client=client,
        groundability_threshold=0.5,
    )
    assert res.eval_split is not None
    assert res.eval_split.tiny_fallback is True
    assert res.eval_split.holdout_ids == []
    report_txt = res.report_path.read_text(encoding="utf-8")
    assert "tiny eval set" in report_txt.lower() or "holdout" in report_txt.lower()
    assert "## 6. What Still Fails and Why" in report_txt
    assert "## 10. Caveats" in report_txt
    assert "caveat" in report_txt.lower()


def test_t14_5_report_and_scorecard_show_dev_vs_holdout_gap_and_invariants(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reuse report_dir check directly with holdout enabled run via run_factory
    import forgeai.graph as graph_mod

    evals = _make_21_evals()
    cases = evals[:4] + evals[12:15] + evals[17:20]
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=4, kept=4), "out_of_scope": BucketDropStats(generated=3, kept=3), "edge": BucketDropStats(generated=3, kept=3)},
        total_generated=10,
        total_kept=10,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(cases), drop_log=drop_log, warnings=[]),
    )

    split = split_eval_set(cases, holdout_frac=0.25, seed=42)
    first_holdout_q = split.holdout_cases[0].question

    def _perfect_dev_imperfect_holdout(messages, schema):
        last = str(messages[-1].content)
        if schema is None and "User Question:" not in last:
            return "Dev achieved 1.00 while holdout scored lower."
        q_part = last.split("User Question:")[-1].strip()
        if first_holdout_q in q_part:
            return json.dumps({"answer": "Wrong ungrounded value 999.", "sources": [], "refused": False})
        if "cafeteria" in q_part.lower() or "soup" in q_part.lower():
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if "lubrication" in q_part.lower() or "09:00" in q_part or "gamma-" in q_part.lower():
            return json.dumps({"answer": "Routine dome lubrication runs between 09:00 and 12:00 UTC.", "sources": ["notes.md"], "refused": False})
        return json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    cfg = _test_config(tmp_path)
    fake = FakeLLM(responses=_setup_pre_evalgen_queue() + [_perfect_dev_imperfect_holdout] * 25)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    res = run_factory(
        brief="Answer observatory booking, dome lubrication, and cafeteria soup questions.",
        docs_dir=_docs_dir(tmp_path),
        run_name="holdout-report-check",
        auto=True,
        max_iter=1,
        config=cfg,
        llm_client=client,
        groundability_threshold=0.5,
    )
    rdir = cfg.runs_dir / "holdout-report-check"
    assert (rdir / "holdout_results.json").is_file()
    assert (rdir / "eval_split.json").is_file()
    scorecard_txt = (rdir / "scorecard.md").read_text(encoding="utf-8")
    report_txt = (rdir / "report.md").read_text(encoding="utf-8")
    assert "Holdout" in scorecard_txt
    assert "Dev vs Holdout" in report_txt
    assert "gap" in report_txt.lower()
    # Verify Section 6 fails-only invariant (none of the passing dev IDs appear in Section 6!)
    sec6 = report_txt.split("## 6. What Still Fails and Why")[1].split("## 7.")[0]
    for dev_id in split.split_info.dev_ids:
        assert dev_id not in sec6
    assert "## 10. Caveats" in report_txt


def test_t14_6_repeat_eval_computes_variance_stats(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forgeai.graph as graph_mod

    evals = _make_21_evals()[:4]
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=4, kept=4)},
        total_generated=4,
        total_kept=4,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(evals), drop_log=drop_log, warnings=[]),
    )

    def _responder(messages, schema):
        last = str(messages[-1].content)
        if schema is None and "User Question:" not in last:
            return "Variance run complete."
        return json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    stub_scores = iter([0.80, 0.90, 1.00])

    def _stub_repeat_scorer(_agent, _cases) -> EvalSummary:
        sc = next(stub_scores)
        return EvalSummary(
            overall_score=sc,
            pass_rate=sc,
            grounded_rate=1.0,
            refusal_accuracy=1.0,
            bucket_scores={"answerable": BucketScoreSummary(count=4, passed=4, pass_rate=sc, mean_score=sc)},
        )

    cfg = _test_config(tmp_path, no_holdout=True)
    fake = FakeLLM(responses=_setup_pre_evalgen_queue() + [_responder] * 10)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    res = run_factory(
        brief="Answer observatory booking questions.",
        docs_dir=_docs_dir(tmp_path),
        run_name="repeat-check",
        auto=True,
        max_iter=0,
        no_holdout=True,
        repeat_eval=3,
        repeat_scorer=_stub_repeat_scorer,
        config=cfg,
        llm_client=client,
        groundability_threshold=0.5,
    )
    assert res.repeat_eval_stats is not None
    assert res.repeat_eval_stats.repeats == 3
    assert res.repeat_eval_stats.min_score == 0.80
    assert res.repeat_eval_stats.max_score == 1.00
    assert res.repeat_eval_stats.mean_score == pytest.approx(0.90, abs=1e-4)
    rep_txt = res.report_path.read_text(encoding="utf-8")
    assert "min=0.8000" in rep_txt or "0.8000" in rep_txt
    assert "mean=0.9000" in rep_txt or "0.9000" in rep_txt


def test_t14_cli_flags_dry_run_support(tmp_path: Path, capsys) -> None:
    docs = _docs_dir(tmp_path)
    rc = forge_main(
        [
            "--brief",
            "Answer telescope rules.",
            "--docs",
            str(docs),
            "--dry-run",
            "--holdout-frac",
            "0.25",
            "--no-holdout",
            "--repeat-eval",
            "2",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "no_holdout=True" in out
    assert "repeat_eval=2" in out


def test_t14_rt_red_team_edge_cases(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red-team: bounds validation, crash/resume at eval_holdout, budget exhaustion, legacy checkpoint, and real bypass_cache repeat_eval."""
    import forgeai.graph as graph_mod
    from forgeai.stages.optimizer import classify_failure, propose_targeted_patch

    docs = _docs_dir(tmp_path)

    # 1. CLI & API invalid bounds rejected cleanly
    assert forge_main(["--brief", "T", "--docs", str(docs), "--dry-run", "--holdout-frac", "-0.1"]) == 2
    assert forge_main(["--brief", "T", "--docs", str(docs), "--dry-run", "--holdout-frac", "0.9"]) == 2
    assert forge_main(["--brief", "T", "--docs", str(docs), "--dry-run", "--repeat-eval", "0"]) == 2
    assert forge_main(["--brief", "T", "--docs", str(docs), "--dry-run", "--repeat-eval", "25"]) == 2
    cfg_bad = _test_config(tmp_path)
    with pytest.raises(ValueError, match="holdout_frac"):
        run_factory(brief="Obs", docs_dir=docs, auto=True, holdout_frac=0.8, config=cfg_bad)
    with pytest.raises(ValueError, match="repeat_eval"):
        run_factory(brief="Obs", docs_dir=docs, auto=True, repeat_eval=0, config=cfg_bad)

    # 2. Direct leakage guard in classify_failure and propose_targeted_patch
    evals = _make_21_evals()
    hc = evals[15]  # oos-004
    fake_cls = FakeLLM(responses=[{"category": "prompt_defect", "rationale": "x"}])
    cls_client = LLMClient(
        config=cfg_bad,
        chat_factory=lambda *_: fake_cls,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    from forgeai.schemas import AgentDefinition, CaseResult, CaseScores, OutputContract, Provenance, Requirements, RetrievalConfig

    bad_res = CaseResult(
        case_id=hc.id,
        answer="wrong",
        scores=CaseScores(grounded=True, correct=True, refusal_ok=True),
        judged_by="llm",
    )
    with pytest.raises(HoldoutLeakageError):
        classify_failure(hc, bad_res, llm_client=cls_client, forbidden_cases=[hc])

    dummy_agent = AgentDefinition(
        name="a",
        version="v0",
        system_prompt="## Role and Scope\nAnswer docs.\n## Grounding and Citations\nUse retrieved text [source: <filename>].\n## Refusal Policy\nI cannot answer this.",
        retrieval=RetrievalConfig(),
        output_contract=OutputContract(
            refusal_format="I cannot answer.", citation_format="[source: <filename>]"
        ),
        provenance=Provenance(requirements_hash="h"),
    )
    dummy_req = Requirements(scope="S", audience="A", tone="T", must_answer=["Q"], must_refuse=["X"])
    dev_case = evals[0]
    leaking_res = CaseResult(
        case_id=dev_case.id,
        answer=f"Accidentally echoed {hc.question}",
        scores=CaseScores(grounded=True, correct=False, refusal_ok=True),
        failure_category="prompt_defect",
        judged_by="deterministic",
    )
    with pytest.raises(HoldoutLeakageError):
        propose_targeted_patch(
            agent=dummy_agent,
            requirements=dummy_req,
            cases=[dev_case],
            results=[leaking_res],
            llm_client=cls_client,
            tried_signatures=set(),
            forbidden_cases=[hc],
        )

    # 3. Crash injected at eval_holdout + resume completes holdout_results.json cleanly, AND real bypass_cache repeat_eval
    cases_10 = evals[:4] + evals[12:15] + evals[17:20]
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=4, kept=4), "out_of_scope": BucketDropStats(generated=3, kept=3), "edge": BucketDropStats(generated=3, kept=3)},
        total_generated=10,
        total_kept=10,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(cases_10), drop_log=drop_log, warnings=[]),
    )

    def _ok_responder(messages, schema):
        last = str(messages[-1].content)
        if schema is None and "User Question:" not in last:
            return "Resumed holdout run complete."
        q_part = last.split("User Question:")[-1].strip()
        if "cafeteria" in q_part.lower() or "soup" in q_part.lower():
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if "lubrication" in q_part.lower() or "09:00" in q_part or "gamma-" in q_part.lower():
            return json.dumps({"answer": "Routine dome lubrication runs between 09:00 and 12:00 UTC.", "sources": ["notes.md"], "refused": False})
        return json.dumps({"answer": "Researchers may book telescope slots up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    cfg_crash = _test_config(tmp_path / "ho_crash")
    fake_ho_crash = FakeLLM(responses=_setup_pre_evalgen_queue() + [_ok_responder] * 15)
    client_ho_crash = LLMClient(
        config=cfg_crash,
        chat_factory=lambda *_: fake_ho_crash,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    with pytest.raises(RuntimeError, match="Injected crash at node 'eval_holdout'"):
        run_factory(
            brief="Answer observatory booking, dome lubrication, and cafeteria soup questions.",
            docs_dir=docs,
            run_name="ho-crash",
            auto=True,
            max_iter=0,
            repeat_eval=2,
            config=cfg_crash,
            llm_client=client_ho_crash,
            groundability_threshold=0.5,
            inject_crash_at="eval_holdout",
        )

    fake_ho_res = FakeLLM(responses=[_ok_responder] * 20)
    client_ho_res = LLMClient(
        config=cfg_crash,
        chat_factory=lambda *_: fake_ho_res,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    res_ho = run_factory(
        brief="Answer observatory booking, dome lubrication, and cafeteria soup questions.",
        docs_dir=docs,
        run_name="ho-crash",
        auto=True,
        max_iter=0,
        resume=True,
        config=cfg_crash,
        llm_client=client_ho_res,
        groundability_threshold=0.5,
    )
    assert res_ho.holdout_record is not None
    assert res_ho.repeat_eval_stats is not None
    assert res_ho.repeat_eval_stats.repeats == 2
    assert (cfg_crash.runs_dir / "ho-crash" / "holdout_results.json").is_file()
    assert (cfg_crash.runs_dir / "ho-crash" / "repeat_eval.json").is_file()

    # 4. Budget exhaustion inside eval_holdout does not crash and finishes report cleanly
    cfg_bud = _test_config(tmp_path / "ho_bud", max_calls=15)  # 7 setup + 7 dev = 14 calls; holdout hits budget cap 15
    fake_bud = FakeLLM(responses=_setup_pre_evalgen_queue() + [_ok_responder] * 30)
    client_bud = LLMClient(
        config=cfg_bud,
        chat_factory=lambda *_: fake_bud,
        embeddings_factory=lambda *_: _HoldoutTestEmbedder(),
        clock=fake_clock,
    )
    res_bud = run_factory(
        brief="Answer observatory booking, dome lubrication, and cafeteria soup questions.",
        docs_dir=docs,
        run_name="ho-budget",
        auto=True,
        max_iter=0,
        config=cfg_bud,
        llm_client=client_bud,
        groundability_threshold=0.5,
    )
    assert res_bud.report_path.is_file()
    assert "budget" in res_bud.stop_reason.lower()

    # 5. Legacy checkpoint without eval_split/dev_evals resumes gracefully
    from forgeai.graph import _load_checkpoint

    legacy_ckpt_dir = tmp_path / "legacy_run"
    legacy_ckpt_dir.mkdir(parents=True)
    raw_ckpt = json.loads((cfg_crash.runs_dir / "ho-crash" / "checkpoint.json").read_text(encoding="utf-8"))
    for k in ("eval_split", "dev_evals", "holdout_evals", "holdout_record", "repeat_eval_stats", "holdout_frac", "no_holdout", "repeat_eval"):
        raw_ckpt.pop(k, None)
    (legacy_ckpt_dir / "checkpoint.json").write_text(json.dumps(raw_ckpt), encoding="utf-8")
    loaded_legacy = _load_checkpoint(legacy_ckpt_dir / "checkpoint.json")
    assert loaded_legacy["dev_evals"] == loaded_legacy["evals"]
    assert loaded_legacy["holdout_evals"] == []
