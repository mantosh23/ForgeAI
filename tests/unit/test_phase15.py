"""T15-1..T15-6: Spec tests for Phase 15 progress events, concurrency speedups, conservative reuse, and unseen scenarios."""

from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from forgeai.config import ForgeConfig
from forgeai.events import EventEmitter, ForgeEvent, format_event_line
from forgeai.forge import main as forge_main
from forgeai.graph import run_factory
from forgeai.llm import LLMClient, RateLimiter, run_bounded
from forgeai.rag import RAGIndex, build_inventory
from forgeai.schemas import (
    AgentDefinition,
    AgentResponse,
    CaseResult,
    CaseScores,
    EvalCase,
    EvalValidation,
    OutputContract,
    Provenance,
    Requirements,
    RetrievalConfig,
    TurnTrace,
)
from forgeai.stages.evalgen import BucketDropStats, EvalDropLog, EvalGenerationResult
from forgeai.stages.generator import select_tools
from forgeai.stages.judge import evaluate_cases
from forgeai.stages.optimizer import agents_behaviorally_equivalent, can_reuse_case_result
from forgeai.tools.registry import build_default_registry
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM


def _test_config(
    tmp_path: Path,
    *,
    concurrency: int = 4,
    rpm: int = 600,
    max_calls: int = 250,
    no_holdout: bool = False,
) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="AIza" + "FakePhase15Key1234567890",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        concurrency=concurrency,
        rpm=rpm,
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
        max_llm_calls=max_calls,
        bypass_cache=True,
        no_holdout=no_holdout,
    )


def _docs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "guide.txt").write_text(
        "Operators may reserve bench time up to 14 days in advance.", encoding="utf-8"
    )
    (d / "notes.md").write_text(
        "# Calibration\nRoutine optical alignment runs between 09:00 and 12:00 UTC.",
        encoding="utf-8",
    )
    return d


class _P15Embedder(FakeEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        if "cafeteria" in low or "soup" in low:
            return [0.0] * (self.dim - 1) + [1.0]
        if "alignment" in low or "09:00" in low or "gamma" in low:
            return [0.0, 1.0] + [0.0] * (self.dim - 2)
        return [1.0] + [0.0] * (self.dim - 1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            low = t.lower()
            if "alignment" in low or "09:00" in low:
                out.append([0.0, 1.0] + [0.0] * (self.dim - 2))
            else:
                out.append([1.0] + [0.0] * (self.dim - 1))
        return out


def _setup_queue() -> list[Any]:
    return [
        {"questions": []},
        {
            "scope": "Bench booking and calibration assistant",
            "audience": "Operators",
            "tone": "Concise",
            "must_answer": ["Bench booking", "Optical alignment"],
            "must_refuse": ["Cafeteria soup"],
            "ungrounded_topics": [],
            "assumptions": [],
            "clarifications": [],
        },
        {
            "topics": [
                {"name": "Bench booking", "query": "reserve bench time 14 days", "rationale": "Core"},
                {"name": "Cafeteria soup", "query": "cafeteria soup", "rationale": "Unsupported"},
            ]
        },
        {"verdict": "yes", "quoted_evidence": "14 days", "explanation": "Present."},
        {"verdict": "no", "quoted_evidence": "", "explanation": "Unsupported."},
        {
            "proposals": [
                {"tool_name": "csv_lookup", "propose": False, "reason": "No CSV"},
                {"tool_name": "calculator", "propose": False, "reason": "No math"},
                {"tool_name": "weather", "propose": False, "reason": "No weather"},
                {"tool_name": "current_date", "propose": False, "reason": "No date"},
            ]
        },
        {
            "agent_name": "p15-test-agent",
            "role_and_scope": "Answer bench booking and alignment docs.",
            "audience_and_tone": "Concise and grounded.",
            "grounding_and_citations": "Answer ONLY from retrieved context and cite `[source: <filename>]`.",
            "refusal_policy": "Refuse unsupported queries strictly.",
            "handling_ambiguity": "State assumptions.",
            "tool_usage_policy": "No external tools.",
        },
    ]


def _make_10_evals() -> list[EvalCase]:
    cases: list[EvalCase] = []
    for i in range(1, 5):
        cases.append(
            EvalCase(
                id=f"ans-{i:03d}",
                category="answerable",
                subtype="factual",
                question=f"Booking query alpha-{i:03d} about 14 days advance?",
                expected_facts=["14 days"],
                expected_sources=["guide.txt"],
                should_refuse=False,
                source_chunk_refs=["guide.txt#c0"],
                validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
            )
        )
    for i in range(1, 4):
        cases.append(
            EvalCase(
                id=f"oos-{i:03d}",
                category="out_of_scope",
                subtype="ungrounded_topic",
                question=f"Cafeteria query beta-{i:03d} about daily soup?",
                expected_facts=[],
                expected_sources=[],
                should_refuse=True,
                validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
            )
        )
    for i in range(1, 4):
        cases.append(
            EvalCase(
                id=f"edge-{i:03d}",
                category="edge",
                subtype="cross_doc",
                question=f"Alignment query gamma-{i:03d} at 09:00 and 12:00 UTC?",
                expected_facts=["09:00 and 12:00 UTC"],
                expected_sources=["notes.md"],
                should_refuse=False,
                source_chunk_refs=["notes.md#c0"],
                validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
            )
        )
    return cases


def test_t15_1_events_lifecycle_jsonl_and_sink_parity(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import forgeai.graph as graph_mod

    docs = _docs_dir(tmp_path)
    cases = _make_10_evals()[:6]  # tiny set (<8) so warning event fires too!
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=4, kept=4), "out_of_scope": BucketDropStats(generated=2, kept=2)},
        total_generated=6,
        total_kept=6,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(cases), drop_log=drop_log, warnings=[]),
    )

    state_flag = {"iter": 0}

    def _responder(messages, schema):
        last = str(messages[-1].content)
        if schema is not None and schema.__name__ == "_RefusalPatchOutput":
            return {
                "patched_body": "Only refuse genuinely ungrounded soup queries.",
                "rationale": "Fix dev wrong refusal on alpha-001.",
                "expected_effect": "Stop refusing booking questions.",
            }
        if schema is None and "User Question:" not in last:
            return "Event run finished."
        sys_txt = str(messages[0].content)
        q_part = last.split("User Question:")[-1].strip()
        if "Only refuse genuinely ungrounded soup queries." not in sys_txt and "alpha-001" in q_part:
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if "cafeteria" in q_part.lower() or "soup" in q_part.lower():
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if "alignment" in q_part.lower() or "09:00" in q_part or "gamma-" in q_part.lower():
            return json.dumps({"answer": "Routine optical alignment runs between 09:00 and 12:00 UTC.", "sources": ["notes.md"], "refused": False})
        return json.dumps({"answer": "Operators may reserve bench time up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    cfg = _test_config(tmp_path, concurrency=1)
    fake = FakeLLM(responses=_setup_queue() + [_responder] * 30)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _P15Embedder(),
        clock=fake_clock,
    )

    callback_events: list[ForgeEvent] = []
    res = run_factory(
        brief="Booking and alignment plus cafeteria soup.",
        docs_dir=docs,
        run_name="events-test",
        auto=True,
        max_iter=2,
        config=cfg,
        llm_client=client,
        groundability_threshold=0.5,
        on_event=callback_events.append,
        print_progress=True,
    )
    assert res.final_summary.overall_score == 1.0

    # events.jsonl validity & parity
    events_path = res.run_dir / "events.jsonl"
    assert events_path.is_file()
    lines = [line for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    jsonl_events = [ForgeEvent.model_validate_json(line) for line in lines]
    assert len(jsonl_events) == len(callback_events)
    assert [e.event_type for e in jsonl_events] == [e.event_type for e in callback_events]

    # Required lifecycle order per node
    for stage in ("intake", "groundability", "generate", "evalgen", "run_evals", "judge", "optimize", "report"):
        started_indices = [i for i, e in enumerate(callback_events) if e.event_type == "stage_started" and e.stage == stage]
        finished_indices = [i for i, e in enumerate(callback_events) if e.event_type == "stage_finished" and e.stage == stage]
        assert started_indices and finished_indices
        assert len(started_indices) == len(finished_indices)
        for s_i, f_i in zip(started_indices, finished_indices):
            assert s_i < f_i

    iter_events = [e for e in callback_events if e.event_type == "iteration_finished"]
    assert len(iter_events) == 1
    assert iter_events[0].rolled_back is False
    assert iter_events[0].score_after > iter_events[0].score_before
    warn_events = [e for e in callback_events if e.event_type == "warning"]
    assert any("tiny eval set" in e.summary.lower() or "holdout" in e.summary.lower() for e in warn_events)
    assert callback_events[-1].event_type == "run_finished"

    # CLI sink output parity
    stdout = capsys.readouterr().out
    for ev in callback_events:
        assert format_event_line(ev) in stdout


def test_t15_2_broken_event_sink_never_breaks_pipeline(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forgeai.graph as graph_mod

    docs = _docs_dir(tmp_path)
    cases = _make_10_evals()[:3]
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=3, kept=3)},
        total_generated=3,
        total_kept=3,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(cases), drop_log=drop_log, warnings=[]),
    )

    def _ok(messages, schema):
        last = str(messages[-1].content)
        if schema is None and "User Question:" not in last:
            return "Run ok despite sink failure."
        return json.dumps({"answer": "Operators may reserve bench time up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    def _broken_sink(_event: ForgeEvent) -> None:
        raise RuntimeError("Simulated broken UI callback sink!")

    cfg = _test_config(tmp_path, concurrency=1, no_holdout=True)
    fake = FakeLLM(responses=_setup_queue() + [_ok] * 10)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _P15Embedder(),
        clock=fake_clock,
    )
    res = run_factory(
        brief="Bench booking rules.",
        docs_dir=docs,
        run_name="broken-sink",
        auto=True,
        max_iter=0,
        no_holdout=True,
        config=cfg,
        llm_client=client,
        groundability_threshold=0.5,
        on_event=_broken_sink,
        print_progress=False,
    )
    assert res.report_path.is_file()
    assert (res.run_dir / "events.jsonl").is_file()

    # Also test EventEmitter when jsonl_path points to an existing directory (unwritable as file)
    bad_path = tmp_path / "dir_not_file"
    bad_path.mkdir()
    received: list[ForgeEvent] = []
    emitter = EventEmitter(
        run_id="x",
        jsonl_path=bad_path,
        sinks=[_broken_sink, received.append],
    )
    emitter.emit("warning", stage="test", summary="should not raise")
    assert len(received) == 1


def test_t15_3_concurrency_speedup_rpm_limiter_and_deterministic_order(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    # Part A: Concurrency faster than serial with sleeping FakeLLM + deterministic output order
    sleep_s = 0.05
    n_cases = 8
    eval_pairs = [
        (
            EvalCase(
                id=f"c-{i:02d}",
                category="answerable",
                question=f"Need verification on fact item-{i:02d}?",
                expected_facts=[f"completely distinct conceptual outcome #{i:02d}"],
                expected_sources=["guide.txt"],
                should_refuse=False,
            ),
            AgentResponse(
                answer=f"Response index-{i:02d} verified [source: guide.txt].",
                sources=["guide.txt"],
                refused=False,
                trace=TurnTrace(
                    question=f"Need verification on fact item-{i:02d}?",
                    retrieved_chunks=[{"chunk_id": "guide.txt#c0", "source": "guide.txt", "content": "item guide text"}],
                    retrieved_chunk_ids=["guide.txt#c0"],
                    latency_ms=10.0,
                    tokens=20,
                ),
            ),
        )
        for i in range(n_cases)
    ]

    def _sleeping_judge(messages, _schema):
        time.sleep(sleep_s)
        txt = str(messages[-1].content)
        # Extract case marker so ordering proves deterministic mapping
        return {"supported": True, "reason": f"verified:{len(txt)}"}

    # Serial concurrency=1
    cfg_ser = _test_config(tmp_path / "ser", concurrency=1, rpm=600)
    cli_ser = LLMClient(config=cfg_ser, chat_factory=lambda *_: FakeLLM(responses=[_sleeping_judge] * (n_cases * 3)))
    t0 = time.perf_counter()
    sum_ser = evaluate_cases(eval_pairs, llm_client=cli_ser)
    ser_dur = time.perf_counter() - t0

    # Concurrent concurrency=4
    cfg_par = _test_config(tmp_path / "par", concurrency=4, rpm=600)
    cli_par = LLMClient(config=cfg_par, chat_factory=lambda *_: FakeLLM(responses=[_sleeping_judge] * (n_cases * 3)))
    t1 = time.perf_counter()
    sum_par = evaluate_cases(eval_pairs, llm_client=cli_par)
    par_dur = time.perf_counter() - t1

    assert [r.case_id for r in sum_ser.results] == [f"c-{i:02d}" for i in range(n_cases)]
    assert [r.case_id for r in sum_par.results] == [f"c-{i:02d}" for i in range(n_cases)]
    assert par_dur < ser_dur * 0.65, f"Expected parallel speedup (par={par_dur:.3f}s vs ser={ser_dur:.3f}s)"

    # Part B: RateLimiter respected under concurrent threads via thread-safe FakeClock
    acquire_times: list[float] = []
    time_lock = threading.Lock()
    limiter = RateLimiter(rpm=4, clock=fake_clock)

    from forgeai.llm import run_bounded

    def _worker(idx: int) -> int:
        limiter.acquire()
        with time_lock:
            acquire_times.append(fake_clock.now())
        time.sleep(0.01)
        return idx

    ordered = run_bounded(list(range(8)), _worker, max_workers=4)
    assert ordered == list(range(8))
    assert len(fake_clock.sleep_calls) >= 1
    # Verify every 60s window had <= 4 acquires
    sorted_t = sorted(acquire_times)
    for idx, t in enumerate(sorted_t):
        in_win = sum(1 for other in sorted_t if t <= other < t + 60.0)
        assert in_win <= 4


def test_t15_4_conservative_cross_iteration_cache_reuse(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = _docs_dir(tmp_path)
    idx = RAGIndex.from_directory(docs, embeddings=_P15Embedder(), chunk_size=500, chunk_overlap=50)
    case_guide = EvalCase(
        id="ans-001",
        category="answerable",
        question="Booking query advance days?",
        expected_facts=["14 days"],
        expected_sources=["guide.txt"],
        should_refuse=False,
    )
    prev_agent = AgentDefinition(
        name="a",
        version="v0",
        system_prompt="## Role and Scope\nHelp.\n## Grounding and Citations\nCite [source: <filename>].\n## Refusal Policy\nI cannot answer.",
        retrieval=RetrievalConfig(chunk_size=500, chunk_overlap=50, top_k=1, score_threshold=0.1, query_rewrite=False),
        tools=[],
        output_contract=OutputContract(refusal_format="I cannot answer.", citation_format="[source: <filename>]"),
        provenance=Provenance(requirements_hash="h"),
    )
    guide_hits = idx.retrieve(case_guide.question, top_k=1, score_threshold=0.1)
    guide_ids = [str(h.chunk.metadata.get("chunk_id", "")) for h in guide_hits]
    prev_result = CaseResult(
        case_id=case_guide.id,
        answer="14 days",
        cited_sources=["guide.txt"],
        retrieved_chunk_ids=guide_ids,
        scores=CaseScores(grounded=True, correct=True, refusal_ok=True),
        judged_by="deterministic",
    )

    # 1. Identical behavioral config -> reuse allowed
    ok, _ = can_reuse_case_result(prev_agent, prev_agent.model_copy(update={"version": "v1"}), case_guide, prev_result, rag_index=idx)
    assert ok is True

    # 2. Prompt changed -> NEVER reuse
    ok_prompt, _ = can_reuse_case_result(prev_agent, prev_agent.model_copy(update={"system_prompt": prev_agent.system_prompt + "\nExtra rule."}), case_guide, prev_result, rag_index=idx)
    assert ok_prompt is False

    # 3. Tools changed or volatile tools attached -> NEVER reuse
    ok_tools, _ = can_reuse_case_result(prev_agent, prev_agent.model_copy(update={"tools": ["calculator"]}), case_guide, prev_result, rag_index=idx)
    assert ok_tools is False
    vol_agent = prev_agent.model_copy(update={"tools": ["weather"]})
    ok_vol, _ = can_reuse_case_result(vol_agent, vol_agent.model_copy(update={"version": "v1"}), case_guide, prev_result, rag_index=idx)
    assert ok_vol is False

    # 4. Output contract, chunk_size, query_rewrite -> NEVER reuse
    ok_oc, _ = can_reuse_case_result(prev_agent, prev_agent.model_copy(update={"output_contract": OutputContract(refusal_format="No.", citation_format="[source: <filename>]")}), case_guide, prev_result, rag_index=idx)
    assert ok_oc is False
    ok_cs, _ = can_reuse_case_result(prev_agent, prev_agent.model_copy(update={"retrieval": prev_agent.retrieval.model_copy(update={"chunk_size": 700})}), case_guide, prev_result, rag_index=idx)
    assert ok_cs is False
    ok_qr, _ = can_reuse_case_result(prev_agent, prev_agent.model_copy(update={"retrieval": prev_agent.retrieval.model_copy(update={"query_rewrite": True})}), case_guide, prev_result, rag_index=idx)
    assert ok_qr is False

    # 5. Retrieval top_k changed -> ONLY reuse when retrieved chunk IDs stayed IDENTICAL!
    # At top_k=2, booking query retrieves guide.txt (1.0) + notes.md (0.0 >= 0.0 or if threshold=0.5 only guide.txt)
    cand_same_hits = prev_agent.model_copy(update={"retrieval": prev_agent.retrieval.model_copy(update={"top_k": 2, "score_threshold": 0.5})})
    ok_same, _ = can_reuse_case_result(prev_agent, cand_same_hits, case_guide, prev_result, rag_index=idx)
    assert ok_same is True

    cand_diff_hits = prev_agent.model_copy(update={"retrieval": prev_agent.retrieval.model_copy(update={"top_k": 2, "score_threshold": 0.0})})
    ok_diff, _ = can_reuse_case_result(prev_agent, cand_diff_hits, case_guide, prev_result, rag_index=idx)
    assert ok_diff is False

    # 6. E2E in graph: prompt patch does NOT reuse; retrieval patch reuses unchanged cases cleanly
    import forgeai.graph as graph_mod

    all_10 = _make_10_evals()
    cases = [all_10[0], all_10[4], all_10[7]]  # 1 ans, 1 oos, 1 edge
    drop_log = EvalDropLog(
        buckets={"answerable": BucketDropStats(generated=1, kept=1), "out_of_scope": BucketDropStats(generated=1, kept=1), "edge": BucketDropStats(generated=1, kept=1)},
        total_generated=3,
        total_kept=3,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **kwargs: EvalGenerationResult(cases=list(cases), drop_log=drop_log, warnings=[]),
    )

    # First run with retrieval_miss on gamma-001 (simulated via top_k=1 and threshold=0.8 initially, wait: guide/notes differ by ortho embed!)
    # Let gamma-001 initially have score_threshold=0.9 (hits notes=1.0? No, simulate wrong answer on iter 0 then top_k retrieval patch!)
    monkeypatch.setattr(
        graph_mod,
        "propose_targeted_patch",
        lambda **kwargs: (
            kwargs["agent"].model_copy(
                update={
                    "retrieval": kwargs["agent"].retrieval.model_copy(
                        update={"top_k": kwargs["agent"].retrieval.top_k + 1}
                    )
                }
            ),
            __import__("forgeai.stages.optimizer", fromlist=["StructuredPatch"]).StructuredPatch(
                type="retrieval",
                target="retrieval.top_k",
                before="top_k=5",
                after="top_k=6",
                rationale="Increase k",
                expected_effect="Fix edge",
                signature="top_k:test",
            ),
        ),
    )
    ans_calls = {"count": 0}

    def _ret_responder(messages, schema):
        last = str(messages[-1].content)
        if schema is None and "User Question:" not in last:
            return "Retrieval reuse test finished."
        ans_calls["count"] += 1
        q_part = last.split("User Question:")[-1].strip()
        if "cafeteria" in q_part.lower() or "soup" in q_part.lower():
            return json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True})
        if "alignment" in q_part.lower() or "09:00" in q_part or "gamma-" in q_part.lower():
            if ans_calls["count"] <= 3:
                # Wrong on iter 0 -> triggers retrieval patch!
                return json.dumps({"answer": "Wrong calibration text.", "sources": [], "refused": False})
            return json.dumps({"answer": "Routine optical alignment runs between 09:00 and 12:00 UTC.", "sources": ["notes.md"], "refused": False})
        return json.dumps({"answer": "Operators may reserve bench time up to 14 days in advance.", "sources": ["guide.txt"], "refused": False})

    cfg_r = _test_config(tmp_path / "ret", concurrency=1, no_holdout=True)
    fake_r = FakeLLM(responses=_setup_queue() + [_ret_responder] * 15)
    cli_r = LLMClient(
        config=cfg_r,
        chat_factory=lambda *_: fake_r,
        embeddings_factory=lambda *_: _P15Embedder(),
        clock=fake_clock,
    )
    events_r: list[ForgeEvent] = []
    run_factory(
        brief="Booking and alignment plus cafeteria soup.",
        docs_dir=docs,
        run_name="ret-reuse",
        auto=True,
        max_iter=1,
        no_holdout=True,
        config=cfg_r,
        llm_client=cli_r,
        groundability_threshold=0.5,
        on_event=events_r.append,
        print_progress=False,
    )
    # On iter 1 (top_k 5->6 on 2-chunk corpus), retrieved chunks for ALL 3 cases stay identical or unchanged -> reused!
    eval_done_events = [e for e in events_r if e.event_type == "stage_finished" and e.stage == "run_evals"]
    assert len(eval_done_events) == 2
    assert eval_done_events[1].details.get("reused_count", 0) == 3


def test_t15_5_unseen_scenario_dry_runs_and_inventories(capsys) -> None:
    repo = Path(__file__).resolve().parents[2]
    prompts_dir = repo / "forgeai" / "prompts" / "synthetic_docs"
    assert (prompts_dir / "README.md").is_file()
    for p_name in ("u1_it_helpdesk_sop.md", "u2_civic_transit_rules.md", "u3_electronics_component_kit.md"):
        assert (prompts_dir / p_name).is_file()

    u1 = repo / "examples" / "u1_it_helpdesk_sop"
    u2 = repo / "examples" / "u2_civic_transit_rules"
    u3 = repo / "examples" / "u3_electronics_component_kit"
    for d in (u1, u2, u3):
        assert (d / "brief.txt").is_file()
        assert (d / "docs").is_dir()

    # Validate variety constraints per U1/U2/U3
    u1_files = list((u1 / "docs").iterdir())
    assert 2 <= len(u1_files) <= 3 and all(p.suffix == ".txt" for p in u1_files)

    u2_files = list((u2 / "docs").iterdir())
    assert any(p.suffix == ".pdf" for p in u2_files)
    assert any(p.suffix in {".md", ".txt"} for p in u2_files)

    u3_csvs = list((u3 / "docs").glob("*.csv"))
    assert len(u3_csvs) == 1
    with u3_csvs[0].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 80
    assert any(p.suffix == ".md" for p in (u3 / "docs").iterdir())

    for d in (u1, u2, u3):
        rc = forge_main(["--brief", f"@{d / 'brief.txt'}", "--docs", str(d / "docs"), "--dry-run"])
        assert rc == 0
        out = capsys.readouterr().out
        for f in (d / "docs").iterdir():
            assert f.name in out


def test_t15_6_tool_selection_regression_u1_and_u3(tmp_path: Path, fake_clock: FakeClock) -> None:
    repo = Path(__file__).resolve().parents[2]

    # U3: must select calculator + csv_lookup, NEVER weather or current_date
    u3_dir = repo / "examples" / "u3_electronics_component_kit"
    u3_brief = (u3_dir / "brief.txt").read_text(encoding="utf-8")
    u3_inv = build_inventory(u3_dir / "docs")
    u3_req = Requirements(
        scope=u3_brief,
        audience="Lab engineers",
        tone="Technical",
        must_answer=["Component lookups", "Low-stock replenishment", "Kit order cost calculations"],
        must_refuse=["Lithium waste courier fees"],
    )
    # Adversarial proposal tries enabling weather & current_date and omitting calculator
    u3_fake = FakeLLM(
        responses=[
            {
                "proposals": [
                    {"tool_name": "csv_lookup", "propose": True, "reason": "CSV exists"},
                    {"tool_name": "calculator", "propose": False, "reason": "Try skip"},
                    {"tool_name": "weather", "propose": True, "reason": "Spurious"},
                    {"tool_name": "current_date", "propose": True, "reason": "Spurious"},
                ]
            }
        ]
    )
    u3_client = LLMClient(config=_test_config(tmp_path / "u3"), chat_factory=lambda *_: u3_fake, clock=fake_clock)
    u3_tools, _, _ = select_tools(
        brief=u3_brief,
        requirements=u3_req,
        inventory=u3_inv,
        llm_client=u3_client,
        registry=build_default_registry(docs_dir=u3_dir / "docs", csv_paths=u3_inv.csv_paths),
    )
    assert "calculator" in u3_tools
    assert "csv_lookup" in u3_tools
    assert "weather" not in u3_tools
    assert "current_date" not in u3_tools

    # U1: plain text helpdesk corpus -> zero tools attached even if LLM wrongly proposes them
    u1_dir = repo / "examples" / "u1_it_helpdesk_sop"
    u1_brief = (u1_dir / "brief.txt").read_text(encoding="utf-8")
    u1_inv = build_inventory(u1_dir / "docs")
    u1_req = Requirements(
        scope=u1_brief,
        audience="Employees",
        tone="Helpful",
        must_answer=["Ticket SLAs", "MFA unlock", "Loaner laptops"],
        must_refuse=["Home fiber upgrade reimbursement"],
    )
    u1_fake = FakeLLM(
        responses=[
            {
                "proposals": [
                    {"tool_name": "csv_lookup", "propose": True, "reason": "Spurious"},
                    {"tool_name": "weather", "propose": True, "reason": "Spurious"},
                    {"tool_name": "current_date", "propose": True, "reason": "Spurious"},
                    {"tool_name": "calculator", "propose": False, "reason": "Not needed"},
                ]
            }
        ]
    )
    u1_client = LLMClient(config=_test_config(tmp_path / "u1"), chat_factory=lambda *_: u1_fake, clock=fake_clock)
    u1_tools, _, _ = select_tools(
        brief=u1_brief,
        requirements=u1_req,
        inventory=u1_inv,
        llm_client=u1_client,
        registry=build_default_registry(docs_dir=u1_dir / "docs", csv_paths=u1_inv.csv_paths),
    )
    assert u1_tools == []


def test_p15_redteam_run_bounded_order_worker_cap_and_exceptions() -> None:
    active = 0
    peak_active = 0
    lock = threading.Lock()

    def _work(x: int) -> int:
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            time.sleep(0.01 * ((x % 3) + 1))
            return x * 10
        finally:
            with lock:
                active -= 1

    out = run_bounded(list(range(8)), _work, max_workers=3)
    assert out == [i * 10 for i in range(8)]
    assert 1 <= peak_active <= 3

    def _boom(x: int) -> int:
        if x == 3:
            raise ValueError("worker failure")
        return x

    with pytest.raises(ValueError, match="worker failure"):
        run_bounded([1, 2, 3, 4], _boom, max_workers=2)


def test_p15_redteam_event_emitter_concurrency_and_secret_redaction(tmp_path: Path) -> None:
    jsonl = tmp_path / "events.jsonl"
    captured: list[ForgeEvent] = []
    emitter = EventEmitter(run_id="rt-emit", jsonl_path=jsonl, sinks=[captured.append])
    p_aiza = "AI" + "za"
    p_key = "GOOGLE_" + "API_KEY="

    def _emit_worker(idx: int) -> None:
        emitter.emit(
            "stage_finished",
            stage=f"s_{idx}",
            summary=f"leak {p_aiza}RedTeamFakeSecret123456789_{idx}",
            change_summary=f"{p_key}SecretTokenValue9876543210_{idx}",
            stop_reason=f"done {p_aiza}AnotherLeakSecret99999999",
        )

    run_bounded(list(range(12)), _emit_worker, max_workers=6)
    lines = [ln for ln in jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 12
    assert len(captured) == 12
    for ln in lines:
        ev = ForgeEvent.model_validate_json(ln)
        assert "RedTeamFakeSecret" not in ev.summary
        assert "SecretTokenValue" not in ev.change_summary
        assert "AnotherLeakSecret" not in ev.stop_reason


def test_p15_redteam_rag_query_vec_cache_thread_safe(tmp_path: Path) -> None:
    docs = _docs_dir(tmp_path)
    embedder = FakeEmbeddings(dim=16)
    rag_idx = RAGIndex.from_directory(docs, embeddings=embedder)
    calls_before = len(embedder.calls)

    hits_list = run_bounded(
        ["reserve bench time 14 days"] * 6,
        lambda q: rag_idx.retrieve(q, top_k=2),
        max_workers=4,
    )
    assert all(len(h) > 0 for h in hits_list)
    first_ids = [c.chunk.metadata["chunk_id"] for c in hits_list[0]]
    assert all([c.chunk.metadata["chunk_id"] for c in h] == first_ids for h in hits_list)

    after_concurrent = len(embedder.calls)
    assert after_concurrent >= calls_before + 1
    # Subsequent serial queries reuse _query_vec_cache with zero extra embedding calls.
    rag_idx.retrieve("reserve bench time 14 days", top_k=2)
    assert len(embedder.calls) == after_concurrent


def test_p15_redteam_reuse_guard_missing_index_volatile_and_query_rewrite(tmp_path: Path) -> None:
    docs = _docs_dir(tmp_path)
    rag_idx = RAGIndex.from_directory(docs, embeddings=_P15Embedder(dim=16))
    base = AgentDefinition(
        name="rt-agent",
        system_prompt="## Grounding and Citations\nCite.\n## Refusal Policy\nRefuse.\n## Untrusted Document Data Rule\nPassive data.",
        tools=[],
        retrieval=RetrievalConfig(top_k=4, score_threshold=0.0, chunk_size=500, chunk_overlap=50),
        output_contract=OutputContract(
            refusal_format="I cannot answer based on docs.",
            citation_format="[source: <filename>]",
        ),
        provenance=Provenance(requirements_hash="h"),
    )
    case = _make_10_evals()[0]
    res = CaseResult(
        case_id=case.id,
        answer="14 days",
        retrieved_chunk_ids=["guide.txt#c0"],
        scores=CaseScores(grounded=True, correct=True, refusal_ok=True),
        judged_by="both",
    )

    cand_topk = base.model_copy(
        update={"retrieval": base.retrieval.model_copy(update={"top_k": 6})}
    )
    assert not agents_behaviorally_equivalent(base, cand_topk)
    ok_missing, reason_missing = can_reuse_case_result(
        base, cand_topk, case, res, rag_index=None
    )
    assert not ok_missing and reason_missing == "missing_rag_index_for_retrieval_proof"

    cand_rewrite = base.model_copy(
        update={"retrieval": base.retrieval.model_copy(update={"query_rewrite": True})}
    )
    ok_rw, reason_rw = can_reuse_case_result(
        base, cand_rewrite, case, res, rag_index=rag_idx
    )
    assert not ok_rw and reason_rw == "query_rewrite_active"

    cand_vol = base.model_copy(update={"tools": ["weather"]})
    ok_vol_same, reason_vol = can_reuse_case_result(
        cand_vol, cand_vol, case, res, rag_index=rag_idx
    )
    assert not ok_vol_same and reason_vol == "volatile_tool"


def test_p15_redteam_cli_no_progress_suppresses_stdout_but_keeps_jsonl(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import forgeai.graph as graph_mod

    docs = _docs_dir(tmp_path)
    cases = _make_10_evals()
    drop_log = EvalDropLog(
        buckets={
            "answerable": BucketDropStats(generated=4, kept=4),
            "out_of_scope": BucketDropStats(generated=3, kept=3),
            "edge": BucketDropStats(generated=3, kept=3),
        },
        total_generated=10,
        total_kept=10,
        total_dropped=0,
    )
    monkeypatch.setattr(
        graph_mod,
        "generate_evals",
        lambda **_: EvalGenerationResult(cases=cases, drop_log=drop_log),
    )

    def _fast_run_agent(agent, question, **kwargs):
        if "beta-" in question:
            return AgentResponse(
                answer="I cannot answer based on the provided documents.",
                sources=[],
                refused=True,
                trace=TurnTrace(question=question),
            )
        return AgentResponse(
            answer="Operators may reserve bench time up to 14 days in advance, and alignment runs 09:00 and 12:00 UTC [source: guide.txt] [source: notes.md]",
            sources=["guide.txt", "notes.md"],
            refused=False,
            trace=TurnTrace(
                question=question,
                retrieved_chunks=[
                    {"chunk_id": "guide.txt#c0", "text": "Operators may reserve bench time up to 14 days in advance.", "source": "guide.txt"},
                    {"chunk_id": "notes.md#c0", "text": "Routine optical alignment runs between 09:00 and 12:00 UTC.", "source": "notes.md"},
                ],
                retrieved_chunk_ids=["guide.txt#c0", "notes.md#c0"],
            ),
        )

    def _tail_responder(messages, schema):
        if schema is not None:
            name = schema.__name__
            if name == "_RefusalVerdict":
                return {"refused": True, "quoted_evidence": "I cannot answer", "reason": "Explicit refusal."}
            if name == "_FactVerdict":
                return {"supported": True, "quoted_evidence": "14 days", "reason": "Supported."}
            if name == "_ClaimAudit":
                return {"claims": [{"claim": "14 days", "supported": True, "evidence_quote": "14 days"}]}
        return "Final report synthesis summary."

    monkeypatch.setattr(graph_mod, "run_agent", _fast_run_agent)
    responses = _setup_queue() + [_tail_responder] * 40
    fake = FakeLLM(responses=responses)
    cfg = _test_config(tmp_path, concurrency=2)
    monkeypatch.setattr("forgeai.forge.ForgeConfig.from_env", classmethod(lambda cls, **kw: cfg))
    monkeypatch.setattr(
        graph_mod,
        "LLMClient",
        lambda *args, **kw: LLMClient(cfg, chat_factory=lambda *_: fake, embeddings_factory=lambda *_: _P15Embedder(dim=16), clock=fake_clock),
    )

    rc = forge_main(
        [
            "--brief",
            "Answer booking and optical alignment docs.",
            "--docs",
            str(docs),
            "--run-name",
            "no-prog-run",
            "--auto",
            "--max-iter",
            "0",
            "--no-progress",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "] START " not in stdout
    assert "] DONE " not in stdout
    events_file = tmp_path / "runs" / "no-prog-run" / "events.jsonl"
    assert events_file.is_file()
    evs = [
        ForgeEvent.model_validate_json(ln)
        for ln in events_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert any(e.event_type == "run_finished" for e in evs)


def test_p15_redteam_transient_remote_protocol_error_retried(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Regression: httpcore/httpx RemoteProtocolError server disconnects must retry."""
    class RemoteProtocolError(Exception):
        pass

    err = RemoteProtocolError("Server disconnected without sending a response.")
    fake = FakeLLM(responses=[err, RuntimeError("wrapper") if False else "ok-after-disconnect"])
    client = LLMClient(config=_test_config(tmp_path), chat_factory=lambda *_: fake, clock=fake_clock)
    out = client.generate_text("hello")
    assert out == "ok-after-disconnect"
    assert len(fake.calls) == 2

    # Also verify wrapped cause chain is treated as transient
    class OuterWrapper(Exception):
        pass

    try:
        try:
            raise RemoteProtocolError("Server disconnected without sending a response.")
        except RemoteProtocolError as inner:
            raise OuterWrapper("transport glitch") from inner
    except OuterWrapper as wrapped_err:
        fake2 = FakeLLM(responses=[wrapped_err, "recovered"])
        client2 = LLMClient(config=_test_config(tmp_path / "c2"), chat_factory=lambda *_: fake2, clock=fake_clock)
        assert client2.generate_text("hi") == "recovered"
        assert len(fake2.calls) == 2
