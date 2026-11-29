"""Phase 16 live smoke: headless Streamlit launch, helper build run, results load, and live chat."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
import io
from pathlib import Path

import pytest

from forgeai.ui_helpers import (
    ForgeRunController,
    LaunchOptions,
    UploadPayload,
    ask_loaded_agent,
    create_export_zip_bytes,
    load_run_artifacts,
    prepare_run_workspace,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.live
def test_p16_live_headless_ui_build_results_and_chat(tmp_path: Path) -> None:
    runs_dir = tmp_path / "ui_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()

    # 1. Launch Streamlit headless server cleanly and verify HTTP health endpoint
    env = dict(**__import__("os").environ)
    env["FORGEAI_RUNS_DIR"] = str(runs_dir)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(REPO_ROOT / "app.py"),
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
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health_url = f"http://127.0.0.1:{port}/_stcore/health"
        healthy = False
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                pytest.fail(f"Streamlit exited early ({proc.returncode}):\n{out}")
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200 and resp.read().decode("utf-8").strip() == "ok":
                        healthy = True
                        break
            except Exception:
                time.sleep(0.3)
        assert healthy, "Headless Streamlit server failed health check within 25s"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as page_resp:
            assert page_resp.status == 200
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    # 2. Run a small scenario through the UI helper controller using uploaded docs
    u1_dir = REPO_ROOT / "examples" / "u1_it_helpdesk_sop"
    brief = (u1_dir / "brief.txt").read_text(encoding="utf-8").strip()
    uploads = [
        UploadPayload(name=p.name, data=p.read_bytes())
        for p in sorted((u1_dir / "docs").iterdir())
        if p.is_file()
    ]
    run_id, run_dir, uploads_dir, saved_names = prepare_run_workspace(
        brief=brief,
        files=uploads,
        runs_dir=runs_dir,
        run_name="ui-live-smoke",
    )
    assert len(saved_names) == len(uploads)

    ctrl = ForgeRunController(runs_dir=runs_dir)
    opts = LaunchOptions(
        brief=brief,
        docs_dir=str(uploads_dir),
        run_name=run_id,
        runs_dir=str(runs_dir),
        auto=True,
        approve=False,
        max_iter=1,
        holdout_frac=0.25,
        no_cache=True,
    )
    ctrl.start_run(opts)
    build_deadline = time.monotonic() + 600.0
    while ctrl.is_active() and time.monotonic() < build_deadline:
        time.sleep(1.0)
    snap = ctrl.snapshot()
    assert snap.status == "completed", f"UI run did not complete: status={snap.status}, err={snap.error_message}"
    assert snap.completed_cleanly is True

    # Verify artifact structure parity with CLI runs
    expected_artifacts = (
        "requirements.json",
        "groundability.json",
        "agent_v0.yaml",
        "agent_final.yaml",
        "evals.json",
        "evalgen_drop_log.json",
        "eval_split.json",
        "results_iter_0.json",
        "iteration_log.json",
        "holdout_results.json",
        "scorecard.md",
        "report.md",
        "events.jsonl",
        "run_meta.json",
        "checkpoint.json",
    )
    for fname in expected_artifacts:
        assert (run_dir / fname).is_file(), f"Missing artifact {fname} from UI run"
    assert (run_dir / "faiss_index" / "index.faiss").is_file()
    assert (run_dir / "faiss_index" / "chunks.json").is_file()

    # 3. Load results through UI helper & verify export zip
    view = load_run_artifacts(run_dir)
    assert view.has_holdout is True
    assert view.final_score is not None and view.final_score >= 0.70
    zip_raw = create_export_zip_bytes(run_dir)
    with zipfile.ZipFile(io.BytesIO(zip_raw)) as zf:
        assert "agent.yaml" in zf.namelist()
        assert "ask.py" in zf.namelist()

    # 4. Ask 2 live chat questions against the built agent (1 grounded, 1 out-of-scope)
    t1, cached_idx = ask_loaded_agent(
        run_dir=run_dir,
        question="What is the maximum borrowing duration for loaner laptops?",
        bypass_cache=True,
    )
    assert t1.error_message == ""
    assert t1.refused is False
    assert t1.answer.strip()
    assert len(t1.sources) >= 1
    assert len(t1.retrieved_chunks) >= 1

    t2, _ = ask_loaded_agent(
        run_dir=run_dir,
        question="What is the maximum home-fiber internet speed upgrade reimbursement amount?",
        rag_index=cached_idx,
        bypass_cache=True,
    )
    assert t2.error_message == ""
    assert t2.refused is True

    # 5. Also verify chat helper on existing demo_run_2 works live
    demo2_dir = REPO_ROOT / "runs" / "demo_run_2"
    if demo2_dir.is_dir():
        td, _ = ask_loaded_agent(
            run_dir=demo2_dir,
            question="Which port agent contact handles berth clearances?",
            bypass_cache=True,
        )
        assert td.error_message == ""
        assert td.answer.strip()

    print(
        f"\n[P16 LIVE SMOKE] run_id={run_id} score={view.final_score:.4f} "
        f"holdout={view.holdout_score} q1_refused={t1.refused} q2_refused={t2.refused}"
    )
