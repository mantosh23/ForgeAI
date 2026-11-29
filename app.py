"""Thin Streamlit UI wrapping ForgeAI's factory graph, results artifacts, and agent runner."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import streamlit as st

from forgeai import ui_helpers
from forgeai.schemas import Requirements
from forgeai.ui_helpers import (
    ALLOWED_UPLOAD_EXTENSIONS,
    ActiveRunConflictError,
    ForgeRunController,
    LaunchOptions,
    RunArtifactsView,
    RunSessionState,
    UploadValidationError,
)

DEFAULT_RUNS_DIR = Path("runs")


def _get_runs_dir() -> Path:
    raw = os.environ.get("FORGEAI_RUNS_DIR", "").strip()
    return Path(raw) if raw else DEFAULT_RUNS_DIR


def _get_controller(runs_dir: Path) -> ForgeRunController:
    if "controller" not in st.session_state:
        st.session_state["controller"] = ForgeRunController(runs_dir=runs_dir)
    return st.session_state["controller"]


def _cache_keys() -> tuple[int, int]:
    salt = st.session_state.setdefault("_ui_cache_salt", time.monotonic_ns())
    epoch = int(st.session_state.setdefault("_ui_cache_epoch", 0))
    return int(salt), epoch


def _bump_cache_epoch() -> None:
    st.session_state["_ui_cache_epoch"] = int(st.session_state.get("_ui_cache_epoch", 0)) + 1


@st.cache_data(show_spinner=False, ttl=30)
def _cached_list_runs(runs_dir_str: str, salt: int, epoch: int) -> list[str]:
    _ = (salt, epoch)
    return ui_helpers.list_runs(Path(runs_dir_str))


@st.cache_data(show_spinner=False, ttl=30)
def _cached_load_run_artifacts(run_dir_str: str, salt: int, epoch: int) -> RunArtifactsView:
    _ = (salt, epoch)
    return ui_helpers.load_run_artifacts(Path(run_dir_str))


@st.cache_data(show_spinner=False, ttl=30)
def _cached_export_zip_bytes(run_dir_str: str, salt: int, epoch: int) -> bytes:
    _ = (salt, epoch)
    return ui_helpers.create_export_zip_bytes(Path(run_dir_str))


def _render_status_panel(snap: RunSessionState) -> None:
    st.subheader(f"Build Progress — `{snap.run_id or 'idle'}` (`{snap.status}`)")
    done_stages = sum(1 for row in snap.stages if row.status in {"done", "warning"})
    total_stages = len(snap.stages)
    st.caption(
        f"Stage progress: {done_stages} / {total_stages} stages finished "
        "(typical uncached build takes ~4-7 minutes depending on corpus size)."
    )

    r1_c1, r1_c2 = st.columns(2)
    r1_c1.metric("Elapsed", f"{snap.elapsed_seconds:.1f}s")
    r1_c2.metric("LLM Calls", f"{snap.llm_calls} / {snap.max_llm_calls}")
    r2_c1, r2_c2 = st.columns(2)
    r2_c1.metric("Tokens", f"{snap.total_tokens:,} / {snap.max_tokens:,}")
    r2_c2.metric("Embeddings", f"{snap.embedding_calls}")

    if snap.max_llm_calls > 0:
        pct = min(1.0, max(snap.llm_calls / float(snap.max_llm_calls), done_stages / max(1, total_stages)))
        st.progress(pct)

    stage_rows = [
        {
            "Stage": row.stage,
            "Status": row.status,
            "Duration (s)": f"{row.duration_seconds:.2f}" if row.duration_seconds is not None else "-",
            "Summary": row.summary,
        }
        for row in snap.stages
    ]
    st.dataframe(stage_rows, width="stretch", hide_index=True)

    if snap.warnings:
        for warn in snap.warnings:
            st.warning(warn)

    if snap.iteration_updates:
        st.markdown("**Optimization Iterations**")
        st.dataframe(snap.iteration_updates, width="stretch", hide_index=True)

    if snap.error_message:
        st.error(snap.error_message)
        if snap.status == "cancelled":
            st.info(
                "Next step: Your run stopped cleanly between stages and saved its checkpoint. "
                "Adjust inputs and start a fresh build or inspect saved artifacts on **Results**."
            )
        else:
            st.info(
                "Next step: Review the message above, adjust your brief or uploaded documents, and retry."
            )
    elif snap.completed_cleanly:
        st.success(
            f"Run `{snap.run_id}` completed ({snap.stop_reason}). "
            "Open **Results** to inspect scores or **Chat with agent** to test replies."
        )


def _render_clarifications_form(controller: ForgeRunController, snap: RunSessionState) -> None:
    st.info("Auto mode is disabled. Answer the brief questions below to continue intake.")
    with st.form("clarifications_form"):
        answers: list[str] = []
        for idx, q in enumerate(snap.pending_questions, start=1):
            ans = st.text_input(f"{idx}. {q}", key=f"clarify_q_{idx}")
            answers.append(ans)
        submitted = st.form_submit_button("Submit Clarifications")
        if submitted:
            controller.submit_clarifications(answers)
            st.rerun()


def _render_approval_form(controller: ForgeRunController, snap: RunSessionState) -> None:
    req = snap.pending_requirements
    if req is None:
        return
    st.info("Human Checkpoint: review or edit extracted requirements before generating the agent.")
    with st.form("approval_form"):
        scope = st.text_area("Scope", value=req.scope, key="approve_scope")
        audience = st.text_input("Audience", value=req.audience, key="approve_audience")
        tone = st.text_input("Tone", value=req.tone, key="approve_tone")
        must_answer_txt = st.text_area(
            "Must Answer (one per line)",
            value="\n".join(req.must_answer),
            key="approve_must_answer",
        )
        must_refuse_txt = st.text_area(
            "Must Refuse (one per line)",
            value="\n".join(req.must_refuse),
            key="approve_must_refuse",
        )
        b_col1, b_col2 = st.columns(2)
        approved = b_col1.form_submit_button("Approve & Continue", type="primary")
        rejected = b_col2.form_submit_button("Reject & Stop")

        if approved:
            edited = Requirements(
                scope=scope.strip() or req.scope,
                audience=audience.strip() or req.audience,
                tone=tone.strip() or req.tone,
                must_answer=[x.strip() for x in must_answer_txt.splitlines() if x.strip()] or req.must_answer,
                must_refuse=[x.strip() for x in must_refuse_txt.splitlines() if x.strip()] or req.must_refuse,
                ungrounded_topics=list(req.ungrounded_topics),
                assumptions=list(req.assumptions),
                clarifications=list(req.clarifications),
            )
            controller.submit_approval(edited, approved=True)
            st.rerun()
        elif rejected:
            controller.submit_approval(None, approved=False)
            st.rerun()


def _render_build_page(runs_dir: Path, api_ok: bool) -> None:
    st.header("Build an agent")
    controller = _get_controller(runs_dir)
    snap = controller.snapshot()
    is_active = snap.status in {"running", "waiting_clarifications", "waiting_approval"}

    if not api_ok:
        st.info(
            "Set `OPENAI_API_KEY` or `GOOGLE_API_KEY` in `.env` (copy `.env.example`) or Hugging Face Space Secrets, then reload before starting a build."
        )

    brief = st.text_area(
        "Agent Brief (what the assistant must answer and refuse)",
        placeholder="Describe target audience, supported topics, calculations/lookups, and unsupported topics to refuse...",
        height=130,
        key="brief_input",
    )
    uploaded_files = st.file_uploader(
        "Corpus Documents (.pdf, .txt, .md, .csv)",
        type=[ext.lstrip(".") for ext in ALLOWED_UPLOAD_EXTENSIONS],
        accept_multiple_files=True,
        help="Upload 1 to 25 source files (max 10 MB per file, 40 MB total).",
        key="docs_uploader",
    )
    st.caption(
        "Supported formats: `.pdf`, `.txt`, `.md`, `.csv` (max 25 files, 10 MB/file). "
        "Typical uncached build runs ~4-7 minutes."
    )

    opt_col1, opt_col2 = st.columns(2)
    with opt_col1:
        auto_mode = st.checkbox("Auto mode (skip interactive questions)", value=True, key="opt_auto")
        approve_mode = st.checkbox(
            "Human checkpoint (edit requirements before build)", value=False, key="opt_approve"
        )
        no_cache = st.checkbox("Bypass disk cache", value=False, key="opt_no_cache")
    with opt_col2:
        max_iter = st.slider("Max optimizer iterations", min_value=1, max_value=3, value=2, key="opt_max_iter")
        holdout_frac = st.slider(
            "Holdout evaluation fraction", min_value=0.0, max_value=0.5, value=0.25, step=0.05, key="opt_holdout"
        )
        run_name_raw = st.text_input("Run name (optional)", value="", key="opt_run_name")

    btn_col1, btn_col2, btn_col3 = st.columns(3)
    start_clicked = btn_col1.button(
        "Start Build",
        type="primary",
        disabled=(not api_ok or is_active),
        key="run_button",
    )
    cancel_clicked = btn_col2.button("Cancel Run", disabled=not is_active, key="cancel_button")
    refresh_clicked = btn_col3.button("Refresh Status", disabled=not is_active, key="refresh_button")

    if cancel_clicked:
        controller.request_cancel()
        st.info("Cancellation requested; pipeline will stop cleanly after the active stage.")

    if start_clicked and not controller.is_active():
        try:
            run_id, _run_dir, uploads_dir, saved = ui_helpers.prepare_run_workspace(
                brief=brief,
                files=uploaded_files or [],
                runs_dir=runs_dir,
                run_name=run_name_raw.strip() or None,
            )
            opts = LaunchOptions(
                brief=brief.strip(),
                docs_dir=str(uploads_dir),
                run_name=run_id,
                runs_dir=str(runs_dir),
                auto=auto_mode,
                approve=approve_mode,
                max_iter=max_iter,
                holdout_frac=holdout_frac,
                no_holdout=(holdout_frac == 0.0),
                no_cache=no_cache,
            )
            controller.start_run(opts)
            _bump_cache_epoch()
            st.success(f"Started run `{run_id}` with {len(saved)} validated document(s).")
            snap = controller.snapshot()
        except (UploadValidationError, ActiveRunConflictError, Exception) as exc:
            st.error(f"{exc} Adjust your brief or files and click **Start Build** again.")

    snap = controller.snapshot()
    if snap.status in {"completed", "failed", "cancelled"} and st.session_state.get("_last_finished_run") != f"{snap.run_id}:{snap.status}":
        st.session_state["_last_finished_run"] = f"{snap.run_id}:{snap.status}"
        _bump_cache_epoch()

    if snap.run_id or snap.status != "idle":
        _render_status_panel(snap)
    else:
        st.info("Ready to build: enter your agent brief, upload documents, and click **Start Build**.")

    if snap.status == "waiting_clarifications":
        _render_clarifications_form(controller, snap)
    elif snap.status == "waiting_approval":
        _render_approval_form(controller, snap)
    elif snap.status == "running" and not refresh_clicked:
        time.sleep(0.4)
        st.rerun()


def _render_results_page(runs_dir: Path) -> None:
    st.header("Results")
    salt, epoch = _cache_keys()
    runs = _cached_list_runs(str(runs_dir), salt, epoch)
    if not runs:
        st.info("No runs found yet. Open **Build an agent** to create your first grounded agent.")
        return

    selected_run = st.selectbox("Select run", runs, key="results_run_select")
    st.session_state["results_active_run"] = selected_run
    try:
        view: RunArtifactsView = _cached_load_run_artifacts(str(runs_dir / selected_run), salt, epoch)
    except Exception as exc:
        st.error(f"Could not load artifacts for `{selected_run}`: {exc}. Choose another run or rebuild.")
        return

    st.subheader(f"Run Summary — `{view.run_id}`")
    if view.stop_reason:
        st.caption(f"Agent: `{view.agent_name or view.run_id}` (`{view.agent_version or 'final'}`) | Stop reason: {view.stop_reason}")
    if not view.has_faiss_index:
        st.info(
            "Prebuilt FAISS index is absent for this run; Results artifacts load normally and Chat will rebuild embeddings if source documents are available."
        )

    m1, m2 = st.columns(2)
    m1.metric("Final Dev Score", f"{view.final_score:.4f}" if view.final_score is not None else "n/a")
    m2.metric("Dev Pass Rate", f"{view.pass_rate:.4f}" if view.pass_rate is not None else "n/a")
    m3, m4 = st.columns(2)
    m3.metric(
        "Holdout Score",
        f"{view.holdout_score:.4f}" if view.has_holdout and view.holdout_score is not None else "n/a (pre-holdout)",
    )
    m4.metric(
        "Dev - Holdout Gap",
        f"{view.dev_holdout_gap:+.4f}" if view.has_holdout and view.dev_holdout_gap is not None else "n/a",
    )

    if view.trajectory:
        st.subheader("Per-Iteration Score Trajectory")
        st.dataframe(view.trajectory, width="stretch", hide_index=True)
        chart_rows: list[dict[str, Any]] = []
        for pt in view.trajectory:
            row: dict[str, Any] = {"Iteration": pt["iteration"], "Dev Score": pt["dev_score"]}
            if pt.get("holdout_score") is not None:
                row["Holdout Score"] = pt["holdout_score"]
            chart_rows.append(row)
        y_cols = ["Dev Score"] + (["Holdout Score"] if any("Holdout Score" in r for r in chart_rows) else [])
        st.line_chart(chart_rows, x="Iteration", y=y_cols)

    if view.scorecard_markdown:
        with st.expander("Scorecard Tables", expanded=True):
            st.markdown(view.scorecard_markdown)

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Attached Tools")
        if view.tools_attached:
            st.dataframe(view.tools_attached, width="stretch", hide_index=True)
        else:
            st.info("No external tools attached (document-grounded RAG only).")
    with c_right:
        st.subheader("Ungrounded Topics")
        if view.ungrounded_topics:
            for topic in view.ungrounded_topics:
                st.warning(topic)
        else:
            st.info("No ungrounded brief topics flagged.")

    st.subheader("Iteration Change Log")
    if view.iteration_logs:
        log_rows = [
            {
                "Iteration": item.get("iteration"),
                "Change": (item.get("change") or {}).get("type", ""),
                "Target": (item.get("change") or {}).get("target", ""),
                "Before -> After": f"{item.get('score_before', 0.0):.4f} -> {item.get('score_after', 0.0):.4f}",
                "Rolled Back": item.get("rolled_back", False),
                "Reason": item.get("reason", ""),
            }
            for item in view.iteration_logs
        ]
        st.dataframe(log_rows, width="stretch", hide_index=True)
    else:
        st.info("No optimizer iterations executed.")

    st.subheader("Failing Cases (Accepted Final + Holdout)")
    if view.failing_cases:
        st.dataframe(view.failing_cases, width="stretch", hide_index=True)
    else:
        st.success("Zero failing cases in the final evaluation.")

    if view.report_markdown:
        with st.expander("Full 10-Section Report", expanded=False):
            st.markdown(view.report_markdown)

    st.subheader("Download Artifacts")
    d1, d2 = st.columns(2)
    if view.agent_yaml_text:
        d1.download_button(
            "Download agent_final.yaml",
            data=view.agent_yaml_text,
            file_name=f"{view.run_id}_agent_final.yaml",
            mime="text/yaml",
            key=f"dl_agent_yaml_{selected_run}",
        )
    if view.report_markdown:
        d2.download_button(
            "Download report.md",
            data=view.report_markdown,
            file_name=f"{view.run_id}_report.md",
            mime="text/markdown",
            key=f"dl_report_md_{selected_run}",
        )
    d3, d4 = st.columns(2)
    if view.evals_json_text:
        d3.download_button(
            "Download evals.json",
            data=view.evals_json_text,
            file_name=f"{view.run_id}_evals.json",
            mime="application/json",
            key=f"dl_evals_json_{selected_run}",
        )
    try:
        zip_bytes = _cached_export_zip_bytes(str(runs_dir / selected_run), salt, epoch)
        d4.download_button(
            "Download Export Bundle (.zip)",
            data=zip_bytes,
            file_name=f"{view.run_id}_bundle.zip",
            mime="application/zip",
            key=f"dl_bundle_zip_{selected_run}",
        )
    except Exception as exc:
        d4.warning(f"Export bundle unavailable: {exc}")


def _render_chat_page(runs_dir: Path, api_ok: bool) -> None:
    st.header("Chat with agent")
    salt, epoch = _cache_keys()
    runs = [r for r in _cached_list_runs(str(runs_dir), salt, epoch) if (runs_dir / r / "agent_final.yaml").is_file()]
    if not runs:
        st.info("No built agents found (`agent_final.yaml`). Open **Build an agent** to build one first.")
        return

    selected_run = st.selectbox("Select agent run", runs, key="chat_run_select")
    view = _cached_load_run_artifacts(str(runs_dir / selected_run), salt, epoch)
    tool_names = [t["tool"] for t in view.tools_attached]
    hdr_col1, hdr_col2 = st.columns([4, 1])
    hdr_col1.caption(
        f"Loaded `{view.agent_name or selected_run}` ({view.agent_version or 'final'}) | "
        f"Tools: `{tool_names or 'none'}`"
    )

    if "chat_histories" not in st.session_state:
        st.session_state["chat_histories"] = {}
    if "chat_rag_cache" not in st.session_state:
        st.session_state["chat_rag_cache"] = {}

    history: list[dict[str, Any]] = st.session_state["chat_histories"].setdefault(selected_run, [])
    if hdr_col2.button("Clear chat", disabled=not history, key=f"chat_clear_{selected_run}"):
        st.session_state["chat_histories"][selected_run] = []
        st.rerun()

    if not view.has_faiss_index:
        if view.docs_available:
            st.info("Prebuilt FAISS index is absent; the first question will rebuild embeddings from source documents.")
        else:
            st.warning(
                "Neither `faiss_index` nor source documents could be located for this run; chat replies may fail until rebuilt."
            )

    if not history:
        st.info(
            "No chat turns yet for this run. Try asking a supported factual question, a calculation/lookup, or an out-of-scope check below."
        )

    for turn in history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            if turn.get("error_message"):
                st.error(turn["error_message"])
                continue
            if turn.get("refused"):
                st.warning("REFUSED (outside grounded document scope)")
            st.markdown(turn["answer"])
            meta_parts: list[str] = []
            if turn.get("sources"):
                meta_parts.append(f"Sources: `{turn['sources']}`")
            if turn.get("tool_calls"):
                meta_parts.append(f"Tools called: `{[tc.get('name') for tc in turn['tool_calls']]}`")
            if meta_parts:
                st.caption(" | ".join(meta_parts))
            with st.expander("Retrieved Chunks & Tool Trace"):
                if turn.get("tool_calls"):
                    st.json(turn["tool_calls"])
                if turn.get("retrieved_chunks"):
                    st.json(turn["retrieved_chunks"])
                else:
                    st.write("No chunks retrieved.")

    if not api_ok:
        st.info("Configure `OPENAI_API_KEY` or `GOOGLE_API_KEY` in `.env` or Hugging Face Space Secrets to send live chat questions.")
        return

    prompt = st.chat_input("Ask the built agent a question...", key="chat_question_input")
    if prompt:
        cached_idx = st.session_state["chat_rag_cache"].get(selected_run)
        result, next_idx = ui_helpers.ask_loaded_agent(
            run_dir=runs_dir / selected_run,
            question=prompt,
            rag_index=cached_idx,
        )
        if next_idx is not None:
            st.session_state["chat_rag_cache"][selected_run] = next_idx
        history.append(
            {
                "question": prompt,
                "answer": result.answer,
                "sources": result.sources,
                "refused": result.refused,
                "tool_calls": result.tool_calls,
                "retrieved_chunks": result.retrieved_chunks,
                "error_message": result.error_message,
            }
        )
        st.rerun()


_CLOUD_ENV_KEYS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "FORGEAI_PROVIDER",
    "FORGEAI_GENERATOR_MODEL",
    "FORGEAI_AGENT_MODEL",
    "FORGEAI_JUDGE_MODEL",
    "FORGEAI_EMBEDDING_MODEL",
)


def _walk_secrets_dict(obj: Any, out: dict[str, str]) -> None:
    if isinstance(obj, Mapping):
        for raw_k, raw_v in obj.items():
            if isinstance(raw_v, Mapping):
                _walk_secrets_dict(raw_v, out)
            elif isinstance(raw_v, str) and raw_v.strip():
                k_up = str(raw_k).strip().upper()
                v_clean = raw_v.strip()
                out[k_up] = v_clean
                if k_up == "GEMINI_API_KEY" and "GOOGLE_API_KEY" not in out:
                    out["GOOGLE_API_KEY"] = v_clean
                if v_clean.startswith("sk-") and "OPENAI_API_KEY" not in out:
                    out["OPENAI_API_KEY"] = v_clean
                elif v_clean.startswith("AIza") and "GOOGLE_API_KEY" not in out:
                    out["GOOGLE_API_KEY"] = v_clean


def _bridge_streamlit_secrets() -> None:
    """Propagate Streamlit Community Cloud `st.secrets` entries into `os.environ` safely."""
    try:
        if hasattr(st.secrets, "load_if_toml_exists"):
            st.secrets.load_if_toml_exists()
        raw_dict = st.secrets.to_dict() if hasattr(st.secrets, "to_dict") else dict(st.secrets)
        flattened: dict[str, str] = {}
        _walk_secrets_dict(raw_dict, flattened)
        for key in _CLOUD_ENV_KEYS:
            val = flattened.get(key)
            if val and not os.environ.get(key):
                os.environ[key] = val
    except Exception:
        # Running locally without `.streamlit/secrets.toml` is expected; ignore cleanly.
        return


def render_app() -> None:
    """Render the thin ForgeAI Streamlit UI."""
    st.set_page_config(page_title="ForgeAI", layout="wide")
    _bridge_streamlit_secrets()
    runs_dir = _get_runs_dir()
    key_status = ui_helpers.check_api_key_status()

    with st.sidebar:
        st.title("ForgeAI")
        page = st.radio(
            "Navigation",
            ["Build an agent", "Results", "Chat with agent"],
            key="nav_page",
        )
        st.divider()
        if key_status.configured:
            st.success(key_status.message)
            st.caption(
                f"Generator: `{key_status.generator_model}`\n\n"
                f"Agent: `{key_status.agent_model}`\n\n"
                f"Judge: `{key_status.judge_model}`"
            )
        else:
            st.warning(key_status.message)

    if page == "Build an agent":
        _render_build_page(runs_dir, key_status.configured)
    elif page == "Results":
        _render_results_page(runs_dir)
    else:
        _render_chat_page(runs_dir, key_status.configured)


render_app()
