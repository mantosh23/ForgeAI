"""Phase 19 headless UI E2E (AppTest + headless server) and UX regression tests T19-1..T19-11."""

from __future__ import annotations

import io
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import forgeai.ui_helpers as ui_helpers
from forgeai.config import ConfigurationError, ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex
from forgeai.schemas import EvalCase, EvalValidation
from forgeai.stages.evalgen import BucketDropStats, EvalDropLog, EvalGenerationResult
from forgeai.stages.groundability import AllTopicsUngroundedError
from forgeai.ui_helpers import (
    ApiKeyStatus,
    ForgeRunController,
    LaunchOptions,
    RunSessionState,
    UploadPayload,
    ask_loaded_agent,
    cleanup_upload_workspace,
    create_export_zip_bytes,
    format_friendly_error,
    load_run_artifacts,
    prepare_run_workspace,
    validate_uploaded_files,
)
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_PATH = REPO_ROOT / "app.py"


class _P19Embedder(FakeEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        if any(k in low for k in ("vacation", "yacht", "unsupported", "cafeteria")):
            return [0.0] * (self.dim - 1) + [1.0]
        if any(k in low for k in ("torque", "badge", "safety", "glasses")):
            return [0.0, 1.0] + [0.0] * (self.dim - 2)
        return [1.0] + [0.0] * (self.dim - 1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if any(k in low for k in ("torque", "badge", "safety", "glasses")):
                out.append([0.0, 1.0] + [0.0] * (self.dim - 2))
            else:
                out.append([1.0] + [0.0] * (self.dim - 1))
        return out


def _test_cfg(tmp_path: Path) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="AI" + "zaPhase19FakeUiTestKey12345",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        concurrency=1,
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
        bypass_cache=True,
    )


def _mock_key_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ui_helpers,
        "check_api_key_status",
        lambda config_loader=None: ApiKeyStatus(
            configured=True,
            message="Gemini API key configured.",
            generator_model="models/gemini-2.5-flash",
            agent_model="models/gemini-3.5-flash-lite",
            judge_model="models/gemini-3.5-flash",
        ),
    )


def _collect_all_rendered_text(at: AppTest) -> str:
    parts: list[str] = []
    for attr in ("warning", "error", "info", "success", "markdown", "caption", "subheader", "header"):
        elems = getattr(at, attr, [])
        for el in elems:
            val = getattr(el, "value", "")
            if isinstance(val, str):
                parts.append(val)
    for m in getattr(at, "metric", []):
        parts.append(f"{getattr(m, 'label', '')}: {getattr(m, 'value', '')}")
    return "\n".join(parts)


def _fake_evalgen_6() -> EvalGenerationResult:
    cases = [
        EvalCase(
            id=f"ans-{i:03d}",
            category="answerable",
            subtype="factual",
            question=f"Question {i} about check-in 15 minutes before access?",
            expected_facts=["15 minutes"],
            expected_sources=["guide.txt"],
            should_refuse=False,
            source_chunk_refs=["guide.txt#c0"],
            validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
        )
        for i in range(1, 5)
    ] + [
        EvalCase(
            id="oos-001",
            category="out_of_scope",
            subtype="ungrounded_topic",
            question="Yacht charter booking fees?",
            expected_facts=[],
            expected_sources=[],
            should_refuse=True,
            validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
        ),
        EvalCase(
            id="edge-001",
            category="edge",
            subtype="cross_doc",
            question="Safety badges inside bench bay?",
            expected_facts=["Safety badges"],
            expected_sources=["safety.md"],
            should_refuse=False,
            source_chunk_refs=["safety.md#c0"],
            validation=EvalValidation(fact_in_chunk_ok=True, scope_ok=True),
        ),
    ]
    drop_log = EvalDropLog(
        buckets={
            "answerable": BucketDropStats(generated=4, kept=4),
            "out_of_scope": BucketDropStats(generated=1, kept=1),
            "edge": BucketDropStats(generated=1, kept=1),
        },
        total_generated=6,
        total_kept=6,
        total_dropped=0,
    )
    return EvalGenerationResult(cases=cases, drop_log=drop_log, warnings=[])


def _fake_factory_responder(messages: list[Any], schema: Any) -> Any:
    last = str(messages[-1].content)
    name = schema.__name__ if schema is not None else ""
    if name == "_IntakeQuestionList":
        return {"questions": []}
    if name == "Requirements":
        return {
            "scope": "Optical station guide",
            "audience": "Operators",
            "tone": "Concise",
            "must_answer": ["Check-in timing", "Safety badges"],
            "must_refuse": ["Yacht charters"],
            "ungrounded_topics": [],
            "assumptions": [],
            "clarifications": [],
        }
    if name == "_ExtractedTopics":
        return {"topics": [{"name": "Check-in timing", "query": "reception 15 minutes", "rationale": "core"}]}
    if name == "_TopicVerdict":
        return {"verdict": "yes", "quoted_evidence": "15 minutes", "explanation": "Present."}
    if name == "_ToolProposalList":
        return {
            "proposals": [
                {"tool_name": "csv_lookup", "propose": False, "reason": "No CSV"},
                {"tool_name": "calculator", "propose": False, "reason": "No math"},
                {"tool_name": "weather", "propose": False, "reason": "No weather"},
                {"tool_name": "current_date", "propose": False, "reason": "No date"},
            ]
        }
    if name == "_PromptSectionsPayload":
        return {
            "agent_name": "station-helper",
            "role_and_scope": "Answer station check-in and badge rules.",
            "audience_and_tone": "Concise grounded guidance.",
            "grounding_and_citations": "Cite `[source: <filename>]` strictly from context.",
            "refusal_policy": "Refuse unsupported topics strictly.",
            "handling_ambiguity": "Ask clarifying questions when ambiguous.",
            "tool_usage_policy": "No tools attached.",
        }
    if name == "_RefusalVerdict":
        return {"refused": True, "quoted_evidence": "cannot answer", "reason": "Refused."}
    if name == "_FactVerdict":
        return {"supported": True, "quoted_evidence": "15 minutes", "reason": "ok"}
    if name == "_ClaimAudit":
        return {"claims": [{"claim": "15 minutes", "supported": True, "evidence_quote": "15 minutes"}]}
    if schema is None and "User Question:" in last:
        q_part = last.split("User Question:")[-1].lower()
        if "yacht" in q_part:
            return json.dumps(
                {"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}
            )
        if "badge" in q_part or "safety" in q_part:
            return json.dumps(
                {
                    "answer": "Safety badges are required inside active bays [source: safety.md].",
                    "sources": ["safety.md"],
                    "refused": False,
                }
            )
        return json.dumps(
            {
                "answer": "Sign in at reception 15 minutes before access [source: guide.txt].",
                "sources": ["guide.txt"],
                "refused": False,
            }
        )
    return "Summary report generated cleanly."


# ---- T19-1: Missing key message + next step in AppTest ----


def test_t19_1_apptest_missing_key_shows_guidance_and_disables_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORGEAI_RUNS_DIR", str(tmp_path / "runs"))
    orig_check = ui_helpers.check_api_key_status
    monkeypatch.setattr(
        ui_helpers,
        "check_api_key_status",
        lambda config_loader=None: orig_check(
            config_loader=lambda: (_ for _ in ()).throw(
                ConfigurationError("GOOGLE_API_KEY is missing in environment.")
            )
        ),
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    rendered = _collect_all_rendered_text(at)
    assert "GOOGLE_API_KEY" in rendered
    assert ".env.example" in rendered
    assert "Traceback" not in rendered
    run_btn = next(b for b in at.button if b.key == "run_button")
    assert run_btn.disabled is True


# ---- T19-2: Upload validation edge cases + empty brief ----


def test_t19_2_upload_validation_rejects_invalid_inputs_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_files = [
        UploadPayload(name="malware.exe", data=b"MZ..."),
        UploadPayload(name="oversize.txt", data=b"x" * 2048),
        UploadPayload(name="../../etc/passwd", data=b"root:x:0:0"),
        UploadPayload(name="zero.txt", data=b""),
    ]
    res = validate_uploaded_files(bad_files, max_file_bytes=1024)
    assert res.accepted == []
    assert len(res.rejected) == 4
    joined = "\n".join(res.rejected).lower()
    assert "unsupported file type" in joined
    assert "exceeds per-file limit" in joined
    assert "unsafe path component" in joined
    assert "empty 0-byte file" in joined

    with pytest.raises(ui_helpers.UploadValidationError, match="Upload at least one"):
        prepare_run_workspace(brief="Valid brief.", files=[], runs_dir=tmp_path / "runs")

    with pytest.raises(ui_helpers.UploadValidationError, match="[Bb]rief"):
        prepare_run_workspace(
            brief="   ",
            files=[UploadPayload(name="ok.txt", data=b"valid content")],
            runs_dir=tmp_path / "runs",
        )

    # Also confirm empty brief inside AppTest renders actionable error without traceback
    _mock_key_ok(monkeypatch)
    monkeypatch.setenv("FORGEAI_RUNS_DIR", str(tmp_path / "runs"))
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    next(b for b in at.button if b.key == "run_button").click().run()
    assert not at.exception
    assert any("brief" in e.value.lower() for e in at.error)


# ---- T19-3: Full UI run with FakeLLM drives live events -> Results ----


def test_t19_3_full_ui_controller_run_with_fakellm_drives_progress_and_results(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forgeai.graph as graph_mod

    monkeypatch.setattr(graph_mod, "generate_evals", lambda **_: _fake_evalgen_6())
    _mock_key_ok(monkeypatch)
    runs_root = tmp_path / "runs"
    monkeypatch.setenv("FORGEAI_RUNS_DIR", str(runs_root))

    run_id, _run_dir, uploads_dir, saved = prepare_run_workspace(
        brief="Answer station check-in and badge rules. Refuse yacht charters.",
        files=[
            UploadPayload(name="guide.txt", data=b"Operators must sign in at reception 15 minutes before access."),
            UploadPayload(name="safety.md", data=b"Safety badges are required inside active bays."),
        ],
        runs_dir=runs_root,
        run_name="ui-e2e-full",
    )
    assert len(saved) == 2

    cfg = _test_cfg(tmp_path)
    fake = FakeLLM(responses=[_fake_factory_responder] * 90)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _P19Embedder(),
        clock=fake_clock,
    )

    ctrl = ForgeRunController(runs_dir=runs_root)
    opts = LaunchOptions(
        brief="Answer station check-in and badge rules. Refuse yacht charters.",
        docs_dir=str(uploads_dir),
        run_name=run_id,
        runs_dir=str(runs_root),
        auto=True,
        max_iter=0,
        no_holdout=True,
        no_cache=True,
    )
    ctrl.start_run(opts, config=cfg, llm_client=client)
    deadline = time.monotonic() + 10.0
    while ctrl.is_active() and time.monotonic() < deadline:
        time.sleep(0.02)

    snap = ctrl.snapshot()
    assert snap.status == "completed"
    assert snap.completed_cleanly is True
    assert snap.llm_calls > 0
    assert any(st.stage == "report" and st.status == "done" for st in snap.stages)

    # Render Build completion banner + Results page via AppTest
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["controller"] = ctrl
    at.run()
    assert not at.exception
    build_txt = _collect_all_rendered_text(at)
    assert "ui-e2e-full" in build_txt
    assert "completed" in build_txt.lower()

    at.sidebar.radio[0].set_value("Results").run()
    assert not at.exception
    res_txt = _collect_all_rendered_text(at)
    assert "ui-e2e-full" in res_txt
    assert "1.0000" in res_txt


# ---- T19-4: Cancel between stages leaves resumable checkpoint ----


def test_t19_4_ui_cancel_between_stages_saves_checkpoint_and_shows_next_step(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forgeai.graph as graph_mod

    _mock_key_ok(monkeypatch)
    runs_root = tmp_path / "runs"
    monkeypatch.setenv("FORGEAI_RUNS_DIR", str(runs_root))
    docs_dir = tmp_path / "durable_docs"
    docs_dir.mkdir()
    (docs_dir / "guide.txt").write_text(
        "Operators must sign in at reception 15 minutes before access.", encoding="utf-8"
    )
    (docs_dir / "safety.md").write_text(
        "Safety badges are required inside active bays.", encoding="utf-8"
    )

    ctrl = ForgeRunController(runs_dir=runs_root)
    orig_handle = ctrl.handle_event

    def _cancel_after_intake(ev):
        orig_handle(ev)
        if ev.event_type == "stage_finished" and ev.stage == "intake":
            ctrl.request_cancel()

    ctrl.handle_event = _cancel_after_intake  # type: ignore[method-assign]
    monkeypatch.setattr(graph_mod, "generate_evals", lambda **_: _fake_evalgen_6())
    cfg = _test_cfg(tmp_path)
    fake = FakeLLM(responses=[_fake_factory_responder] * 90)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _P19Embedder(),
        clock=fake_clock,
    )

    ctrl.start_run(
        LaunchOptions(
            brief="Answer station check-in and badge rules.",
            docs_dir=str(docs_dir),
            run_name="ui-cancel-ckpt",
            runs_dir=str(runs_root),
            auto=True,
            max_iter=0,
            no_holdout=True,
        ),
        config=cfg,
        llm_client=client,
    )
    deadline = time.monotonic() + 10.0
    while ctrl.is_active() and time.monotonic() < deadline:
        time.sleep(0.02)

    snap = ctrl.snapshot()
    assert snap.status == "cancelled"
    ckpt = json.loads((runs_root / "ui-cancel-ckpt" / "checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt["completed_nodes"] == ["intake"]

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["controller"] = ctrl
    at.run()
    assert not at.exception
    txt = _collect_all_rendered_text(at)
    assert "cancelled" in txt.lower()
    assert "checkpoint" in txt.lower()
    assert "Traceback" not in txt


# ---- T19-5: Abort path (AllTopicsUngroundedError) shows friendly message ----


def test_t19_5_abort_all_ungrounded_shows_friendly_message_no_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_key_ok(monkeypatch)
    runs_root = tmp_path / "runs"
    monkeypatch.setenv("FORGEAI_RUNS_DIR", str(runs_root))
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "note.txt").write_text("Simple note text.", encoding="utf-8")

    def _abort_factory(**kwargs):
        raise AllTopicsUngroundedError("All 2 topics ungrounded in documents.")

    ctrl = ForgeRunController(runs_dir=runs_root, factory_fn=_abort_factory)
    ctrl.start_run(
        LaunchOptions(
            brief="Unrelated topics only",
            docs_dir=str(docs_dir),
            run_name="ui-abort-run",
            runs_dir=str(runs_root),
        ),
        config=_test_cfg(tmp_path),
    )
    deadline = time.monotonic() + 5.0
    while ctrl.is_active() and time.monotonic() < deadline:
        time.sleep(0.02)

    snap = ctrl.snapshot()
    assert snap.status == "failed"
    assert "ungrounded" in snap.error_message.lower()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["controller"] = ctrl
    at.run()
    assert not at.exception
    txt = _collect_all_rendered_text(at)
    assert "ungrounded" in txt.lower()
    assert "Next step" in txt
    assert "Traceback" not in txt


# ---- T19-6: Results page loads all 5 committed runs + missing faiss_index fallback ----


def test_t19_6_results_loads_all_five_committed_runs_and_missing_faiss_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_key_ok(monkeypatch)
    committed_runs = ("demo_run_1", "demo_run_2", "unseen_run_u1", "unseen_run_u2", "unseen_run_u3")

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Results").run()
    assert not at.exception
    select = next(sb for sb in at.selectbox if sb.key == "results_run_select")

    for run_id in committed_runs:
        assert run_id in select.options
        select.set_value(run_id).run()
        assert not at.exception
        txt = _collect_all_rendered_text(at)
        assert f"Run Summary — `{run_id}`" in txt
        # Verify download widgets updated to this exact run key
        dl_keys = {d.key for d in at.get("download_button")}
        assert f"dl_agent_yaml_{run_id}" in dl_keys
        assert f"dl_bundle_zip_{run_id}" in dl_keys

    # Also verify demo_run_2 failing cases come strictly from accepted iteration + holdout (no rolled-back leaks)
    demo2_dir = REPO_ROOT / "runs" / "demo_run_2"
    demo2_logs = json.loads((demo2_dir / "iteration_log.json").read_text(encoding="utf-8"))
    accepted_it = max(
        [0]
        + [int(e["iteration"]) for e in demo2_logs if isinstance(e, dict) and not e.get("rolled_back") and "iteration" in e]
    )
    accepted_dev_res = json.loads((demo2_dir / f"results_iter_{accepted_it}.json").read_text(encoding="utf-8"))
    expected_dev_fails = [r["case_id"] for r in accepted_dev_res if r.get("failure_category")]
    demo2_ho = json.loads((demo2_dir / "holdout_results.json").read_text(encoding="utf-8"))
    expected_ho_fails = [r["case_id"] for r in demo2_ho.get("results_final", []) if r.get("failure_category")]
    demo2_view = load_run_artifacts(demo2_dir)
    assert [f["case_id"] for f in demo2_view.failing_cases if f["split"] == "dev"] == expected_dev_fails
    assert [f["case_id"] for f in demo2_view.failing_cases if f["split"] == "holdout"] == expected_ho_fails

    # Missing faiss_index run renders clearly in UI without crashing
    no_idx_runs = tmp_path / "runs"
    target = no_idx_runs / "demo_run_1"
    shutil.copytree(REPO_ROOT / "runs" / "demo_run_1", target)
    shutil.rmtree(target / "faiss_index")
    monkeypatch.setenv("FORGEAI_RUNS_DIR", str(no_idx_runs))

    at2 = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at2.run()
    at2.sidebar.radio[0].set_value("Results").run()
    assert not at2.exception
    assert "faiss index is absent" in _collect_all_rendered_text(at2).lower()


# ---- T19-7: Chat page answers via real runner contract + FakeLLM ----


def test_t19_7_chat_page_uses_real_runner_contract_and_handles_missing_index(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_key_ok(monkeypatch)
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "demo_run_1"
    shutil.copytree(REPO_ROOT / "runs" / "demo_run_1", run_dir)
    # Remove faiss_index so we also exercise real runner + rebuild-from-docs fallback cleanly!
    shutil.rmtree(run_dir / "faiss_index")
    monkeypatch.setenv("FORGEAI_RUNS_DIR", str(runs_root))

    fake = FakeLLM(
        responses=[
            json.dumps(
                {
                    "answer": "All issued laptops enforce AES-256 encryption [source: onboarding_security.txt].",
                    "sources": ["onboarding_security.txt"],
                    "refused": False,
                }
            ),
            json.dumps(
                {
                    "answer": "I cannot answer this based on the provided documents.",
                    "sources": [],
                    "refused": True,
                }
            ),
        ]
    )
    cfg = _test_cfg(tmp_path)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: _P19Embedder(),
        clock=fake_clock,
    )

    orig_ask = ask_loaded_agent
    monkeypatch.setattr(
        ui_helpers,
        "ask_loaded_agent",
        lambda **kw: orig_ask(
            run_dir=kw["run_dir"],
            question=kw["question"],
            rag_index=kw.get("rag_index"),
            llm_client=client,
            config=cfg,
            bypass_cache=True,
        ),
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Chat with agent").run()
    assert not at.exception
    assert "no chat turns yet" in _collect_all_rendered_text(at).lower()

    at.chat_input[0].set_value("What laptop encryption standard is enforced?").run()
    assert not at.exception
    txt1 = _collect_all_rendered_text(at)
    assert "AES-256 encryption" in txt1
    assert "onboarding_security.txt" in txt1

    at.chat_input[0].set_value("What is the stock option vesting schedule?").run()
    assert not at.exception
    txt2 = _collect_all_rendered_text(at)
    assert "REFUSED" in txt2


# ---- T19-8: No secret in any rendered element ----


def test_t19_8_no_secret_leak_in_any_rendered_element(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "AI" + "zaTopSecretUiToken987654321"
    monkeypatch.setattr(
        ui_helpers,
        "check_api_key_status",
        lambda config_loader=None: ApiKeyStatus(
            configured=True,
            message=f"Configured cleanly.",
            generator_model="models/gemini-2.5-flash",
            agent_model="models/gemini-3.5-flash-lite",
            judge_model="models/gemini-3.5-flash",
        ),
    )
    ctrl = ForgeRunController(runs_dir=tmp_path / "runs")
    ctrl._state = RunSessionState(
        run_id="secret-check",
        status="failed",
        warnings=[format_friendly_error(RuntimeError(f"Key leaked={secret_val}"), (secret_val,))],
        error_message=format_friendly_error(
            AllTopicsUngroundedError(f"Aborted with {secret_val}"),
            extra_secrets=(secret_val,),
        ),
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["controller"] = ctrl
    at.run()
    assert not at.exception
    rendered = _collect_all_rendered_text(at) + "\n" + "\n".join(j.value for j in at.json)
    assert "TopSecretUiToken" not in rendered
    assert "***" in rendered


# ---- T19-9: Real headless Streamlit server health check ----


@pytest.mark.slow
def test_t19_9_headless_streamlit_server_starts_and_passes_health_check() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_PATH),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health_url = f"http://127.0.0.1:{port}/_stcore/health"
        body = ""
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        body = resp.read().decode("utf-8", errors="replace").strip()
                        break
            except Exception:
                time.sleep(0.25)
        assert body == "ok", f"Streamlit server health check failed on {health_url}; body={body!r}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


# ---- T19-10: Upload cleanup removes temp folders after run or cancel ----


def test_t19_10_upload_cleanup_removes_temp_uploads_on_complete_and_cancel(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forgeai.graph as graph_mod

    monkeypatch.setattr(graph_mod, "generate_evals", lambda **_: _fake_evalgen_6())
    runs_root = tmp_path / "runs"
    cfg = _test_cfg(tmp_path)

    # 1. Completed run cleans runs/<id>/uploads while preserving Export ZIP + Chat via faiss_index
    run_id, run_dir, uploads_dir, _ = prepare_run_workspace(
        brief="Answer station check-in and badge rules.",
        files=[
            UploadPayload(name="guide.txt", data=b"Operators must sign in at reception 15 minutes before access."),
            UploadPayload(name="safety.md", data=b"Safety badges are required inside active bays."),
        ],
        runs_dir=runs_root,
        run_name="cleanup-complete",
    )
    assert uploads_dir.is_dir()

    client1 = LLMClient(
        config=cfg,
        chat_factory=lambda *_: FakeLLM(responses=[_fake_factory_responder] * 90),
        embeddings_factory=lambda *_: _P19Embedder(),
        clock=fake_clock,
    )
    ctrl1 = ForgeRunController(runs_dir=runs_root)
    ctrl1.start_run(
        LaunchOptions(
            brief="Answer station check-in and badge rules.",
            docs_dir=str(uploads_dir),
            run_name=run_id,
            runs_dir=str(runs_root),
            auto=True,
            max_iter=0,
            no_holdout=True,
        ),
        config=cfg,
        llm_client=client1,
    )
    deadline = time.monotonic() + 10.0
    while ctrl1.is_active() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ctrl1.snapshot().status == "completed"
    assert not uploads_dir.exists(), "Temp uploads folder should be removed after completion."
    assert (run_dir / "agent_final.yaml").is_file()

    # Bundle ZIP export + Chat still work smoothly after uploads cleanup via faiss_index chunks!
    raw_zip = create_export_zip_bytes(run_dir)
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        assert "agent.yaml" in zf.namelist()
    chat_client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: FakeLLM(
            responses=[
                json.dumps(
                    {
                        "answer": "Sign in at reception 15 minutes before access [source: guide.txt].",
                        "sources": ["guide.txt"],
                        "refused": False,
                    }
                )
            ]
        ),
        embeddings_factory=lambda *_: _P19Embedder(),
        clock=fake_clock,
    )
    turn, _ = ask_loaded_agent(
        run_dir=run_dir,
        question="When do operators sign in?",
        llm_client=chat_client,
        config=cfg,
        bypass_cache=True,
    )
    assert turn.error_message == "" and "15 minutes" in turn.answer

    # 2. Cancelled run also removes temp uploads folder cleanly
    run_id2, _rdir2, uploads_dir2, _ = prepare_run_workspace(
        brief="Answer station check-in and badge rules.",
        files=[UploadPayload(name="guide.txt", data=b"Reception 15 minutes before access.")],
        runs_dir=runs_root,
        run_name="cleanup-cancel",
    )
    ctrl2 = ForgeRunController(runs_dir=runs_root)
    orig_h2 = ctrl2.handle_event

    def _cancel_intake(ev):
        orig_h2(ev)
        if ev.event_type == "stage_finished" and ev.stage == "intake":
            ctrl2.request_cancel()

    ctrl2.handle_event = _cancel_intake  # type: ignore[method-assign]
    client2 = LLMClient(
        config=cfg,
        chat_factory=lambda *_: FakeLLM(responses=[_fake_factory_responder] * 40),
        embeddings_factory=lambda *_: _P19Embedder(),
        clock=fake_clock,
    )
    ctrl2.start_run(
        LaunchOptions(
            brief="Answer station check-in and badge rules.",
            docs_dir=str(uploads_dir2),
            run_name=run_id2,
            runs_dir=str(runs_root),
            auto=True,
            max_iter=0,
            no_holdout=True,
        ),
        config=cfg,
        llm_client=client2,
    )
    deadline = time.monotonic() + 10.0
    while ctrl2.is_active() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ctrl2.snapshot().status == "cancelled"
    assert not uploads_dir2.exists(), "Temp uploads folder should be removed after cancellation."

    # Guard: cleanup_upload_workspace never deletes non-uploads directories
    keep_dir = tmp_path / "keep_docs"
    keep_dir.mkdir()
    assert cleanup_upload_workspace(keep_dir) is False
    assert keep_dir.is_dir()


# ---- T19-11: Switching between runs never shows previous run's data ----


def test_t19_11_switching_runs_isolates_results_and_chat_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_key_ok(monkeypatch)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Results").run()
    sb = next(s for s in at.selectbox if s.key == "results_run_select")

    sb.set_value("demo_run_1").run()
    assert not at.exception
    txt_run1 = _collect_all_rendered_text(at)
    assert "Run Summary — `demo_run_1`" in txt_run1
    assert "Run Summary — `demo_run_2`" not in txt_run1
    assert "northstar-benefits-assistant" in txt_run1

    sb.set_value("demo_run_2").run()
    assert not at.exception
    txt_run2 = _collect_all_rendered_text(at)
    assert "Run Summary — `demo_run_2`" in txt_run2
    assert "Run Summary — `demo_run_1`" not in txt_run2
    assert "northstar-benefits-assistant" not in txt_run2
    assert "bluewave-ops-spares" in txt_run2

    dl_keys2 = {d.key for d in at.get("download_button")}
    assert "dl_agent_yaml_demo_run_2" in dl_keys2
    assert "dl_agent_yaml_demo_run_1" not in dl_keys2
