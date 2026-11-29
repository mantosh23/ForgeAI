"""Thin UI glue wrapping ForgeAI's CLI/graph/runner/export APIs without duplicating pipeline logic."""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, Field

from forgeai.config import ConfigurationError, ForgeConfig
from forgeai.events import ForgeEvent
from forgeai.export import export_agent_bundle
from forgeai.graph import RunCancelledError, _sanitize_run_id, run_factory
from forgeai.llm import BudgetExceededError, LLMClient, redact_secrets
from forgeai.rag import RAGIndex, SUPPORTED_EXTENSIONS, resolve_docs_dir
from forgeai.runner import load_agent_definition, run_agent
from forgeai.schemas import AgentDefinition, CaseResult, EvalCase, Requirements
from forgeai.stages.groundability import AllTopicsUngroundedError
from forgeai.stages.intake import IntakeAbortedError
from forgeai.stages.judge import build_eval_summary

ALLOWED_UPLOAD_EXTENSIONS: tuple[str, ...] = tuple(sorted(SUPPORTED_EXTENSIONS))
DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per document
DEFAULT_MAX_TOTAL_BYTES = 40 * 1024 * 1024  # 40 MB combined corpus
DEFAULT_MAX_FILES = 25

STAGE_ORDER: tuple[str, ...] = (
    "intake",
    "groundability",
    "generate",
    "evalgen",
    "run_evals",
    "judge",
    "optimize",
    "eval_holdout",
    "report",
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_RESERVED_BASES = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}


class UploadValidationError(ValueError):
    """Raised when uploaded files or brief fail safety or content checks."""


class ActiveRunConflictError(RuntimeError):
    """Raised if a second factory run is started while one is active in the session."""


class UploadPayload(BaseModel):
    """Lightweight representation of an uploaded document."""

    name: str
    data: bytes


class ValidatedUploads(BaseModel):
    """Summary of accepted vs rejected upload payloads."""

    accepted: list[tuple[str, bytes]] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    total_bytes: int = 0


class LaunchOptions(BaseModel):
    """Single-source UI/CLI execution parameters matching `forge.py` parser flags."""

    brief: str
    docs_dir: str
    run_name: str
    runs_dir: str = "runs"
    auto: bool = True
    approve: bool = False
    max_iter: int = Field(default=3, ge=0, le=3)
    holdout_frac: float = Field(default=0.25, ge=0.0, le=0.5)
    no_holdout: bool = False
    no_cache: bool = False
    repeat_eval: int | None = Field(default=None, ge=1, le=20)


class ApiKeyStatus(BaseModel):
    """Safe API configuration status summary (never carries raw secret values)."""

    configured: bool
    message: str
    generator_model: str = ""
    agent_model: str = ""
    judge_model: str = ""
    max_llm_calls: int = 250
    max_tokens: int = 500_000


class StageProgressEntry(BaseModel):
    """Per-stage progress row displayed on the live build view."""

    stage: str
    status: Literal["pending", "running", "done", "warning", "cancelled", "failed"] = "pending"
    duration_seconds: float | None = None
    summary: str = ""


class RunSessionState(BaseModel):
    """Live UI snapshot updated strictly by Phase 15 ForgeEvent callbacks."""

    run_id: str = ""
    status: Literal[
        "idle",
        "running",
        "waiting_clarifications",
        "waiting_approval",
        "completed",
        "cancelled",
        "failed",
    ] = "idle"
    stages: list[StageProgressEntry] = Field(
        default_factory=lambda: [StageProgressEntry(stage=s) for s in STAGE_ORDER]
    )
    elapsed_seconds: float = 0.0
    llm_calls: int = 0
    embedding_calls: int = 0
    total_tokens: int = 0
    max_llm_calls: int = 250
    max_tokens: int = 500_000
    iteration_updates: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    pending_questions: list[str] = Field(default_factory=list)
    pending_requirements: Requirements | None = None
    stop_reason: str = ""
    error_message: str = ""
    run_dir: str = ""
    completed_cleanly: bool = False


class RunArtifactsView(BaseModel):
    """Normalized run artifacts parsed cleanly across legacy and Phase 14/15 runs."""

    run_id: str
    run_dir: str
    has_holdout: bool = False
    report_markdown: str = ""
    scorecard_markdown: str = ""
    agent_name: str = ""
    agent_version: str = ""
    final_score: float | None = None
    pass_rate: float | None = None
    holdout_score: float | None = None
    holdout_pass_rate: float | None = None
    dev_holdout_gap: float | None = None
    trajectory: list[dict[str, Any]] = Field(default_factory=list)
    iteration_logs: list[dict[str, Any]] = Field(default_factory=list)
    ungrounded_topics: list[str] = Field(default_factory=list)
    tools_attached: list[dict[str, str]] = Field(default_factory=list)
    failing_cases: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    agent_yaml_text: str = ""
    evals_json_text: str = ""
    docs_dir: str = ""
    stop_reason: str = ""
    has_faiss_index: bool = False
    docs_available: bool = False


class ChatTurnResult(BaseModel):
    """Single chat response payload preserving runner contract fields."""

    answer: str = ""
    sources: list[str] = Field(default_factory=list)
    refused: bool = False
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    contract_violation: bool = False
    latency_ms: float = 0.0
    tokens: int = 0
    error_message: str = ""


def _default_stages() -> list[StageProgressEntry]:
    return [StageProgressEntry(stage=s) for s in STAGE_ORDER]


def check_api_key_status(
    config_loader: Callable[[], ForgeConfig] | None = None,
) -> ApiKeyStatus:
    """Safely check whether GOOGLE_API_KEY is configured without echoing any secret."""
    try:
        cfg = (
            config_loader()
            if config_loader is not None
            else ForgeConfig.from_env(require_api_key=True)
        )
    except ConfigurationError as exc:
        safe = redact_secrets(str(exc))
        return ApiKeyStatus(
            configured=False,
            message=(
                f"{safe} Set `OPENAI_API_KEY` or `GOOGLE_API_KEY` in `.env` (see `.env.example`), "
                "your shell environment, or Hugging Face Space Secrets before starting a run or live chat."
            ),
        )
    except Exception as exc:
        return ApiKeyStatus(
            configured=False,
            message=f"Configuration check failed: {redact_secrets(str(exc))}",
        )
    return ApiKeyStatus(
        configured=True,
        message=(
            "OpenAI API key configured."
            if cfg.provider == "openai"
            else "Gemini API key configured."
        ),
        generator_model=cfg.generator_model,
        agent_model=cfg.agent_model,
        judge_model=cfg.judge_model,
        max_llm_calls=cfg.max_llm_calls,
        max_tokens=cfg.max_tokens,
    )


def sanitize_upload_filename(raw_name: str) -> str:
    """Validate and sanitize a single uploaded filename, blocking traversal and hidden files."""
    if not raw_name or "\x00" in raw_name:
        raise UploadValidationError("Invalid empty or null filename.")
    if "/" in raw_name or "\\" in raw_name or ".." in raw_name:
        raise UploadValidationError(f"Unsafe path component in filename: {raw_name!r}")
    base = Path(raw_name).name.strip()
    if not base or base.startswith("."):
        raise UploadValidationError(f"Hidden or empty filename rejected: {raw_name!r}")
    p = Path(base)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported file type {ext or '<none>'} for {base!r}; allowed: {ALLOWED_UPLOAD_EXTENSIONS}."
        )
    stem_clean = _SAFE_NAME_RE.sub("_", p.stem).strip("._-") or "document"
    if stem_clean.upper() in _RESERVED_BASES:
        stem_clean = f"doc_{stem_clean}"
    return f"{stem_clean}{ext}"


def _extract_upload_pair(item: Any) -> tuple[str, bytes]:
    if isinstance(item, UploadPayload):
        return item.name, bytes(item.data)
    if isinstance(item, tuple) and len(item) == 2:
        return str(item[0]), bytes(item[1])
    name = str(getattr(item, "name", "") or "")
    if hasattr(item, "getvalue"):
        data = bytes(item.getvalue())
    elif hasattr(item, "read"):
        data = bytes(item.read())
    else:
        raise UploadValidationError(f"Unsupported upload object for {name!r}.")
    return name, data


def validate_uploaded_files(
    files: Sequence[Any],
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
) -> ValidatedUploads:
    """Validate uploaded documents by filename safety, extension, non-emptiness, count, and size."""
    if len(files) > max_files:
        raise UploadValidationError(
            f"Too many uploaded files ({len(files)}); maximum allowed is {max_files}."
        )

    accepted: list[tuple[str, bytes]] = []
    rejected: list[str] = []
    seen_names: set[str] = set()
    total_bytes = 0

    for item in files:
        try:
            raw_name, raw_bytes = _extract_upload_pair(item)
            safe_name = sanitize_upload_filename(raw_name)
        except UploadValidationError as exc:
            rejected.append(str(exc))
            continue

        if len(raw_bytes) == 0:
            rejected.append(f"Empty 0-byte file rejected: {raw_name!r}")
            continue
        if len(raw_bytes) > max_file_bytes:
            rejected.append(
                f"File exceeds per-file limit ({len(raw_bytes)} > {max_file_bytes} bytes): {raw_name!r}"
            )
            continue
        if total_bytes + len(raw_bytes) > max_total_bytes:
            rejected.append(
                f"Total upload size exceeds limit ({max_total_bytes} bytes) at {raw_name!r}"
            )
            continue

        unique_name = safe_name
        if unique_name in seen_names:
            stem = Path(safe_name).stem
            ext = Path(safe_name).suffix
            counter = 1
            while f"{stem}_{counter}{ext}" in seen_names:
                counter += 1
            unique_name = f"{stem}_{counter}{ext}"

        seen_names.add(unique_name)
        accepted.append((unique_name, raw_bytes))
        total_bytes += len(raw_bytes)

    return ValidatedUploads(accepted=accepted, rejected=rejected, total_bytes=total_bytes)


def prepare_run_workspace(
    *,
    brief: str,
    files: Sequence[Any],
    runs_dir: Path | str = "runs",
    run_name: str | None = None,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
) -> tuple[str, Path, Path, list[str]]:
    """Validate brief and uploaded files, persisting valid docs safely inside `runs/<id>/uploads/`."""
    cleaned_brief = brief.strip()
    if not cleaned_brief:
        raise UploadValidationError("Brief cannot be empty. Describe what the agent must answer and refuse.")
    if not files:
        raise UploadValidationError("Upload at least one valid document (.pdf, .txt, .md, or .csv).")

    validated = validate_uploaded_files(
        files,
        max_files=max_files,
        max_file_bytes=max_file_bytes,
        max_total_bytes=max_total_bytes,
    )
    if not validated.accepted:
        reasons = "; ".join(validated.rejected[:5]) or "No readable files found."
        raise UploadValidationError(f"Zero valid documents remain after validation: {reasons}")

    runs_root = Path(runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)
    run_id = _sanitize_run_id(run_name, runs_root)
    run_dir = runs_root / run_id
    uploads_dir = run_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    uploads_root = uploads_dir.resolve()

    saved: list[str] = []
    for fname, payload in validated.accepted:
        dest = (uploads_dir / fname).resolve()
        if not dest.is_relative_to(uploads_root):
            raise UploadValidationError(f"Resolved path escapes upload folder: {fname!r}")
        dest.write_bytes(payload)
        saved.append(fname)

    return run_id, run_dir, uploads_dir, saved


def cleanup_upload_workspace(
    uploads_dir: Path | str | None,
    *,
    run_dir: Path | str | None = None,
) -> bool:
    """Safely remove temporary `runs/<id>/uploads/` staging folder after a run finishes or cancels."""
    if not uploads_dir:
        return False
    target = Path(uploads_dir)
    if target.name != "uploads" or not target.is_dir():
        return False
    if run_dir is not None and target.resolve() != (Path(run_dir).resolve() / "uploads"):
        return False
    shutil.rmtree(target, ignore_errors=True)
    return not target.exists()


def build_cli_args(options: LaunchOptions) -> list[str]:
    """Build exact `forge.py` CLI argument vector corresponding to `LaunchOptions`."""
    argv: list[str] = [
        "--brief",
        options.brief,
        "--docs",
        options.docs_dir,
        "--run-name",
        options.run_name,
        "--runs-dir",
        options.runs_dir,
        "--max-iter",
        str(int(options.max_iter)),
        "--holdout-frac",
        str(float(options.holdout_frac)),
    ]
    if options.auto:
        argv.append("--auto")
    if options.approve:
        argv.append("--approve")
    if options.no_holdout:
        argv.append("--no-holdout")
    if options.no_cache:
        argv.append("--no-cache")
    if options.repeat_eval is not None:
        argv.extend(["--repeat-eval", str(int(options.repeat_eval))])
    return argv


def options_from_parsed_args(ns: argparse.Namespace) -> LaunchOptions:
    """Reconstruct `LaunchOptions` from `forgeai.forge.build_parser().parse_args(...)`."""
    return LaunchOptions(
        brief=str(ns.brief or ""),
        docs_dir=str(ns.docs or ""),
        run_name=str(ns.run_name or ""),
        runs_dir=str(ns.runs_dir or "runs"),
        auto=bool(getattr(ns, "auto", False)),
        approve=bool(getattr(ns, "approve", False)),
        max_iter=int(getattr(ns, "max_iter", 3)),
        holdout_frac=float(ns.holdout_frac if ns.holdout_frac is not None else 0.25),
        no_holdout=bool(getattr(ns, "no_holdout", False)),
        no_cache=bool(getattr(ns, "no_cache", False)),
        repeat_eval=getattr(ns, "repeat_eval", None),
    )


def launch_options_to_factory_kwargs(options: LaunchOptions) -> dict[str, Any]:
    """Translate `LaunchOptions` directly into `forgeai.graph.run_factory()` kwargs."""
    return {
        "brief": options.brief,
        "docs_dir": options.docs_dir,
        "run_name": options.run_name,
        "auto": bool(options.auto),
        "approve": bool(options.approve),
        "approval_mode": "ui",
        "max_iter": int(options.max_iter),
        "no_cache": bool(options.no_cache),
        "holdout_frac": float(options.holdout_frac),
        "no_holdout": bool(options.no_holdout),
        "repeat_eval": options.repeat_eval,
    }


def format_friendly_error(
    exc: BaseException,
    extra_secrets: tuple[str, ...] = (),
) -> str:
    """Convert internal pipeline errors into safe, plain-English UI messages without secrets."""
    raw = redact_secrets(str(exc), extra_secrets)
    if isinstance(exc, ConfigurationError):
        return (
            f"Configuration required: {raw}. Set `GOOGLE_API_KEY` in `.env` "
            "and ensure agent/judge models differ."
        )
    if isinstance(exc, AllTopicsUngroundedError):
        return (
            f"Run stopped during groundability check: {raw}. "
            "Upload documents covering your brief or adjust unsupported scope topics."
        )
    if isinstance(exc, RunCancelledError):
        return f"Run cancelled between stages: {raw}"
    if isinstance(exc, IntakeAbortedError):
        return f"Run stopped at human approval checkpoint: {raw}"
    if isinstance(exc, BudgetExceededError):
        return f"Run stopped cleanly on budget limit: {raw}"
    if isinstance(exc, UploadValidationError):
        return f"Invalid input: {raw}"
    return f"Run stopped with error ({type(exc).__name__}): {raw}"


def apply_forge_event(state: RunSessionState, event: ForgeEvent) -> RunSessionState:
    """Return an updated `RunSessionState` snapshot from one Phase 15 `ForgeEvent`."""
    next_state = state.model_copy(deep=True)
    next_state.elapsed_seconds = max(next_state.elapsed_seconds, float(event.elapsed_seconds))
    next_state.llm_calls = max(next_state.llm_calls, int(event.llm_calls))
    next_state.embedding_calls = max(next_state.embedding_calls, int(event.embedding_calls))
    next_state.total_tokens = max(next_state.total_tokens, int(event.total_tokens))
    next_state.events.append(event.model_dump(mode="json"))

    stage_map = {s.stage: s for s in next_state.stages}
    if event.stage in stage_map:
        entry = stage_map[event.stage]
        if event.event_type == "stage_started":
            entry.status = "running"
            if event.summary:
                entry.summary = redact_secrets(event.summary)
        elif event.event_type == "stage_finished":
            entry.status = "warning" if entry.status == "warning" else "done"
            if event.duration_seconds is not None:
                entry.duration_seconds = float(event.duration_seconds)
            if event.summary:
                entry.summary = redact_secrets(event.summary)
        elif event.event_type == "warning":
            entry.status = "warning"
            if event.summary:
                entry.summary = redact_secrets(event.summary)

    if event.event_type == "warning" and event.summary:
        next_state.warnings.append(redact_secrets(event.summary))
        if "cancel" in event.summary.lower():
            next_state.status = "cancelled"

    if event.event_type == "iteration_finished":
        next_state.iteration_updates.append(
            {
                "iteration": event.iteration,
                "score_before": event.score_before,
                "score_after": event.score_after,
                "change_summary": redact_secrets(event.change_summary),
                "rolled_back": event.rolled_back,
            }
        )

    if event.event_type == "run_finished":
        next_state.stop_reason = redact_secrets(event.stop_reason or event.summary)
        if "cancel" in (event.stop_reason or "").lower():
            next_state.status = "cancelled"
        else:
            next_state.completed_cleanly = True
            next_state.status = "completed"

    return next_state


class ForgeRunController:
    """Thread-safe controller running `run_factory()` in a background worker per UI session."""

    def __init__(
        self,
        *,
        runs_dir: Path | str = "runs",
        factory_fn: Callable[..., Any] = run_factory,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self._factory_fn = factory_fn
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._clarify_event = threading.Event()
        self._approval_event = threading.Event()
        self._clarify_answers: list[str] = []
        self._approval_payload: tuple[Requirements | None, bool] = (None, False)
        self._secrets: tuple[str, ...] = ()
        self._state = RunSessionState()

    def is_active(self) -> bool:
        with self._lock:
            return self._state.status in {
                "running",
                "waiting_clarifications",
                "waiting_approval",
            } and (self._thread is not None and self._thread.is_alive())

    def snapshot(self) -> RunSessionState:
        with self._lock:
            return self._state.model_copy(deep=True)

    def handle_event(self, event: ForgeEvent) -> None:
        with self._lock:
            self._state = apply_forge_event(self._state, event)

    def request_cancel(self) -> None:
        self._cancel_event.set()
        with self._lock:
            if self._state.status in {"waiting_clarifications", "waiting_approval"}:
                self._clarify_event.set()
                self._approval_event.set()

    def _provide_answers(self, questions: list[str]) -> list[str]:
        self._clarify_event.clear()
        with self._lock:
            self._clarify_answers = []
            self._state.pending_questions = list(questions)
            self._state.status = "waiting_clarifications"
        while not self._clarify_event.wait(timeout=0.05):
            if self._cancel_event.is_set():
                raise RunCancelledError("Run cancelled while waiting for intake clarifications.")
        if self._cancel_event.is_set():
            raise RunCancelledError("Run cancelled while waiting for intake clarifications.")
        with self._lock:
            answers = list(self._clarify_answers)
            self._state.pending_questions = []
            self._state.status = "running"
        return answers

    def submit_clarifications(self, answers: Sequence[str]) -> None:
        with self._lock:
            self._clarify_answers = [str(a) for a in answers]
        self._clarify_event.set()

    def _approve_requirements(self, req: Requirements) -> Requirements:
        self._approval_event.clear()
        with self._lock:
            self._approval_payload = (None, False)
            self._state.pending_requirements = req
            self._state.status = "waiting_approval"
        while not self._approval_event.wait(timeout=0.05):
            if self._cancel_event.is_set():
                raise RunCancelledError("Run cancelled at human approval checkpoint.")
        if self._cancel_event.is_set():
            raise RunCancelledError("Run cancelled at human approval checkpoint.")
        with self._lock:
            edited, approved = self._approval_payload
            self._state.pending_requirements = None
            self._state.status = "running"
        if not approved or edited is None:
            raise IntakeAbortedError("Requirements rejected at UI approval checkpoint.")
        return edited

    def submit_approval(self, req: Requirements | None, *, approved: bool) -> None:
        with self._lock:
            self._approval_payload = (req, bool(approved))
        self._approval_event.set()

    def start_run(
        self,
        options: LaunchOptions,
        *,
        config: ForgeConfig | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        with self._lock:
            if self._state.status in {
                "running",
                "waiting_clarifications",
                "waiting_approval",
            } and (self._thread is not None and self._thread.is_alive()):
                raise ActiveRunConflictError("A ForgeAI run is already active in this session.")

            active_cfg = config or ForgeConfig.from_env(
                require_api_key=llm_client is None,
                runs_dir=Path(options.runs_dir),
                bypass_cache=options.no_cache,
                holdout_frac=options.holdout_frac,
                no_holdout=options.no_holdout,
            )
            self._secrets = (active_cfg.google_api_key,) if active_cfg.google_api_key else ()
            self._cancel_event.clear()
            self._clarify_event.clear()
            self._approval_event.clear()
            self._state = RunSessionState(
                run_id=options.run_name,
                status="running",
                stages=_default_stages(),
                max_llm_calls=active_cfg.max_llm_calls,
                max_tokens=active_cfg.max_tokens,
                run_dir=str(Path(options.runs_dir) / options.run_name),
            )

        def _worker() -> None:
            kwargs = launch_options_to_factory_kwargs(options)
            kwargs["config"] = active_cfg
            if llm_client is not None:
                kwargs["llm_client"] = llm_client
            kwargs["on_event"] = self.handle_event
            kwargs["print_progress"] = False
            kwargs["cancel_check"] = self._cancel_event.is_set
            kwargs["answer_provider"] = None if options.auto else self._provide_answers
            kwargs["approval_fn"] = self._approve_requirements if options.approve else None

            try:
                res = self._factory_fn(**kwargs)
                with self._lock:
                    self._state.status = "completed"
                    self._state.completed_cleanly = True
                    if res is not None and getattr(res, "run_dir", None) is not None:
                        self._state.run_dir = str(res.run_dir)
            except RunCancelledError as exc:
                with self._lock:
                    self._state.status = "cancelled"
                    self._state.error_message = format_friendly_error(exc, self._secrets)
            except Exception as exc:
                with self._lock:
                    self._state.status = "failed"
                    self._state.error_message = format_friendly_error(exc, self._secrets)
            finally:
                cleanup_upload_workspace(
                    options.docs_dir,
                    run_dir=Path(options.runs_dir) / options.run_name,
                )

        thread = threading.Thread(target=_worker, name=f"forgeai-ui-{options.run_name}", daemon=True)
        with self._lock:
            self._thread = thread
        thread.start()


def list_runs(runs_dir: Path | str = "runs") -> list[str]:
    """List persisted run directory IDs sorted newest-modified first."""
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    dirs.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return [p.name for p in dirs]


def _read_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_artifacts(run_dir: Path | str) -> RunArtifactsView:
    """Load report, scorecard, trajectory, tools, groundability, and failures safely (pre- and post-holdout)."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        raise FileNotFoundError(f"Run directory not found: '{rdir}'.")

    meta = _read_json_if_exists(rdir / "run_meta.json") or {}
    opt_sum = _read_json_if_exists(rdir / "optimizer_summary.json") or {}
    ground = _read_json_if_exists(rdir / "groundability.json") or {}
    gen_audit = _read_json_if_exists(rdir / "generation_audit.json") or {}
    iter_logs = _read_json_if_exists(rdir / "iteration_log.json") or []
    holdout = _read_json_if_exists(rdir / "holdout_results.json")
    evals_raw = _read_json_if_exists(rdir / "evals.json")

    report_md = (rdir / "report.md").read_text(encoding="utf-8") if (rdir / "report.md").is_file() else ""
    scorecard_md = (rdir / "scorecard.md").read_text(encoding="utf-8") if (rdir / "scorecard.md").is_file() else ""
    agent_yaml = (rdir / "agent_final.yaml").read_text(encoding="utf-8") if (rdir / "agent_final.yaml").is_file() else ""
    evals_text = (rdir / "evals.json").read_text(encoding="utf-8") if (rdir / "evals.json").is_file() else ""

    agent_name = str(gen_audit.get("agent_name") or "")
    agent_version = ""
    agent_tools: list[str] = list(gen_audit.get("selected_tools") or [])
    if agent_yaml:
        try:
            loaded_agent = AgentDefinition.from_yaml(agent_yaml)
            agent_name = loaded_agent.name
            agent_version = loaded_agent.version
            if loaded_agent.tools:
                agent_tools = list(loaded_agent.tools)
        except Exception:
            pass

    reasons_map = gen_audit.get("tool_reasons") or {}
    tools_attached = [
        {"tool": t, "reason": str(reasons_map.get(t, "Selected during agent generation."))}
        for t in agent_tools
    ]

    ungrounded_topics = [
        str(t.get("topic", ""))
        for t in ground.get("topics", [])
        if isinstance(t, dict) and t.get("status") == "ungrounded"
    ]

    evals_by_id: dict[str, EvalCase] = {}
    if isinstance(evals_raw, list):
        for item in evals_raw:
            try:
                ec = EvalCase.model_validate(item)
                evals_by_id[ec.id] = ec
            except Exception:
                continue

    # Reconstruct trajectory cleanly for both pre-holdout & Phase 14/15 runs
    trajectory: list[dict[str, Any]] = []
    v0_dev_score: float | None = None
    if isinstance(holdout, dict) and "dev_v0_score" in holdout:
        v0_dev_score = float(holdout["dev_v0_score"])
    else:
        res0_raw = _read_json_if_exists(rdir / "results_iter_0.json")
        if isinstance(res0_raw, list) and res0_raw and evals_by_id:
            parsed0 = [CaseResult.model_validate(r) for r in res0_raw]
            matched_pairs = [
                (evals_by_id[r.case_id], r) for r in parsed0 if r.case_id in evals_by_id
            ]
            if matched_pairs:
                v0_dev_score = round(build_eval_summary(matched_pairs).overall_score, 4)

    if v0_dev_score is None and meta.get("final_score") is not None and not iter_logs:
        v0_dev_score = float(meta["final_score"])

    has_holdout = isinstance(holdout, dict)
    holdout_v0 = float(holdout["v0_overall_score"]) if has_holdout and "v0_overall_score" in holdout else None
    holdout_final = float(holdout["final_overall_score"]) if has_holdout and "final_overall_score" in holdout else None

    if v0_dev_score is not None:
        trajectory.append(
            {
                "iteration": 0,
                "dev_score": round(v0_dev_score, 4),
                "holdout_score": round(holdout_v0, 4) if holdout_v0 is not None else None,
                "rolled_back": False,
            }
        )

    for entry in iter_logs:
        it_num = int(entry.get("iteration", len(trajectory)))
        is_last = it_num == len(iter_logs)
        trajectory.append(
            {
                "iteration": it_num,
                "dev_score": round(float(entry.get("score_after", 0.0)), 4),
                "holdout_score": (round(holdout_final, 4) if (is_last and holdout_final is not None) else None),
                "rolled_back": bool(entry.get("rolled_back", False)),
            }
        )

    # Identify failing cases cleanly across accepted final dev iteration + holdout (if present)
    failing_cases: list[dict[str, Any]] = []
    iter_files = sorted(
        rdir.glob("results_iter_*.json"),
        key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1,
    )
    accepted_it = max(
        [0] + [int(e["iteration"]) for e in iter_logs if isinstance(e, dict) and not e.get("rolled_back")]
    )
    accepted_path = rdir / f"results_iter_{accepted_it}.json"
    target_res_path = accepted_path if accepted_path.is_file() else (iter_files[-1] if iter_files else None)
    if target_res_path is not None:
        last_res = _read_json_if_exists(target_res_path) or []
        for item in last_res:
            if isinstance(item, dict) and item.get("failure_category"):
                cid = str(item.get("case_id", ""))
                ec = evals_by_id.get(cid)
                failing_cases.append(
                    {
                        "split": "dev",
                        "case_id": cid,
                        "category": ec.category if ec else "",
                        "failure_category": item.get("failure_category"),
                        "question": ec.question if ec else "",
                        "judge_notes": str(item.get("judge_notes", "")),
                    }
                )
    if has_holdout:
        for item in holdout.get("results_final", []):
            if isinstance(item, dict) and item.get("failure_category"):
                cid = str(item.get("case_id", ""))
                ec = evals_by_id.get(cid)
                failing_cases.append(
                    {
                        "split": "holdout",
                        "case_id": cid,
                        "category": ec.category if ec else "",
                        "failure_category": item.get("failure_category"),
                        "question": ec.question if ec else "",
                        "judge_notes": str(item.get("judge_notes", "")),
                    }
                )

    has_faiss_index = (rdir / "faiss_index" / "chunks.json").is_file()
    docs_available = False
    try:
        _resolve_run_docs_dir(rdir)
        docs_available = True
    except FileNotFoundError:
        docs_available = False

    return RunArtifactsView(
        run_id=str(meta.get("run_id") or rdir.name),
        run_dir=str(rdir),
        has_holdout=has_holdout,
        report_markdown=report_md,
        scorecard_markdown=scorecard_md,
        agent_name=agent_name,
        agent_version=agent_version,
        final_score=float(meta["final_score"]) if meta.get("final_score") is not None else v0_dev_score,
        pass_rate=float(meta["final_pass_rate"]) if meta.get("final_pass_rate") is not None else None,
        holdout_score=holdout_final,
        holdout_pass_rate=(float(holdout["final_pass_rate"]) if has_holdout and "final_pass_rate" in holdout else None),
        dev_holdout_gap=(float(holdout["dev_holdout_gap"]) if has_holdout and "dev_holdout_gap" in holdout else None),
        trajectory=trajectory,
        iteration_logs=list(iter_logs),
        ungrounded_topics=ungrounded_topics,
        tools_attached=tools_attached,
        failing_cases=failing_cases,
        warnings=list(meta.get("warnings") or []),
        agent_yaml_text=agent_yaml,
        evals_json_text=evals_text,
        docs_dir=str(meta.get("docs_dir") or ""),
        stop_reason=str(meta.get("stop_reason") or opt_sum.get("stop_reason") or ""),
        has_faiss_index=has_faiss_index,
        docs_available=docs_available,
    )


def _materialize_docs_from_faiss_chunks(rdir: Path, staging_dir: Path) -> Path | None:
    """Reconstruct readable text snapshots per source when temp uploads were cleaned up."""
    chunks_path = rdir / "faiss_index" / "chunks.json"
    if not chunks_path.is_file():
        return None
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        return None
    by_source: dict[str, list[str]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        src = str((item.get("metadata") or {}).get("source") or "source.txt")
        text = str(item.get("page_content") or "").strip()
        if text:
            by_source.setdefault(Path(src).name, []).append(text)
    if not by_source:
        return None
    staging_dir.mkdir(parents=True, exist_ok=True)
    for fname, parts in by_source.items():
        safe_name = fname if Path(fname).suffix.lower() in SUPPORTED_EXTENSIONS else f"{fname}.txt"
        (staging_dir / safe_name).write_text("\n\n".join(parts), encoding="utf-8")
    return staging_dir


def create_export_zip_bytes(run_dir: Path | str) -> bytes:
    """Export a run via `forgeai.export.export_agent_bundle` and package it as an in-memory ZIP."""
    rdir = Path(run_dir)
    docs_override: Path | None = None
    if (rdir / "uploads").is_dir() and not (rdir / "run_meta.json").is_file():
        docs_override = rdir / "uploads"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        try:
            _resolve_run_docs_dir(rdir, docs_override)
        except FileNotFoundError:
            reconstructed = _materialize_docs_from_faiss_chunks(rdir, tmp_path / "reconstructed_docs")
            if reconstructed is not None:
                docs_override = reconstructed

        out_bundle = tmp_path / f"{rdir.name}_bundle"
        bundle = export_agent_bundle(
            run_dir=rdir,
            docs_dir=docs_override,
            out_dir=out_bundle,
            include_index=True,
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(bundle.bundle_dir.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(bundle.bundle_dir).as_posix())
        return buf.getvalue()


def _resolve_run_docs_dir(run_dir: Path, docs_dir_override: Path | str | None = None) -> Path:
    saved_dir = ""
    saved_root = ""
    for meta_path in (run_dir / "run_meta.json", run_dir / "checkpoint.json"):
        meta = _read_json_if_exists(meta_path)
        if isinstance(meta, dict):
            if not saved_dir and meta.get("docs_dir"):
                saved_dir = str(meta["docs_dir"])
            inv_obj = meta.get("inventory")
            if not saved_root and isinstance(inv_obj, dict) and inv_obj.get("docs_root"):
                saved_root = str(inv_obj["docs_root"])
    idx_meta = _read_json_if_exists(run_dir / "faiss_index" / "meta.json")
    if not saved_root and isinstance(idx_meta, dict) and idx_meta.get("docs_root"):
        saved_root = str(idx_meta["docs_root"])

    resolved = resolve_docs_dir(
        docs_dir_override or saved_dir,
        docs_root=saved_root or saved_dir,
        run_dir=run_dir,
    )
    if resolved is not None and resolved.is_dir():
        return resolved
    raise FileNotFoundError(f"Could not locate documents directory for run '{run_dir.name}'.")


def ask_loaded_agent(
    *,
    run_dir: Path | str,
    question: str,
    rag_index: RAGIndex | None = None,
    llm_client: LLMClient | None = None,
    config: ForgeConfig | None = None,
    bypass_cache: bool = False,
) -> tuple[ChatTurnResult, RAGIndex | None]:
    """Load `agent_final.yaml` from `run_dir` and answer one question via `runner.run_agent`."""
    cleaned_q = question.strip()
    if not cleaned_q:
        return ChatTurnResult(error_message="Please enter a non-empty question."), rag_index

    rdir = Path(run_dir)
    agent_path = rdir / "agent_final.yaml"
    if not agent_path.is_file():
        return (
            ChatTurnResult(error_message=f"Agent definition not found in '{rdir}'."),
            rag_index,
        )

    extra_secrets: tuple[str, ...] = ()
    try:
        cfg = config or (
            llm_client.config
            if llm_client is not None
            else ForgeConfig.from_env(require_api_key=True, bypass_cache=bypass_cache)
        )
        extra_secrets = (cfg.google_api_key,) if cfg.google_api_key else ()
        client = llm_client or LLMClient(config=cfg)
        definition = load_agent_definition(agent_path)
        faiss_dir = rdir / "faiss_index"
        has_saved_index = (faiss_dir / "chunks.json").is_file()
        try:
            docs_dir = _resolve_run_docs_dir(rdir)
        except FileNotFoundError:
            if not has_saved_index and rag_index is None:
                raise FileNotFoundError(
                    f"Neither `faiss_index` nor source documents could be located for run '{rdir.name}'."
                )
            docs_dir = rdir

        active_idx = rag_index
        if active_idx is None:
            if has_saved_index:
                active_idx = RAGIndex.load(faiss_dir, embeddings=client, docs_dir=docs_dir)
            else:
                active_idx = RAGIndex.from_directory(
                    docs_dir,
                    embeddings=client,
                    chunk_size=definition.retrieval.chunk_size,
                    chunk_overlap=definition.retrieval.chunk_overlap,
                )

        resp = run_agent(
            definition,
            cleaned_q,
            rag_index=active_idx,
            docs_dir=docs_dir,
            llm_client=client,
            config=cfg,
            bypass_cache=bypass_cache,
        )
        chunks = resp.trace.retrieved_chunks if resp.trace is not None else []
        latency = resp.trace.latency_ms if resp.trace is not None else 0.0
        tokens = resp.trace.tokens if resp.trace is not None else 0
        return (
            ChatTurnResult(
                answer=redact_secrets(resp.answer, extra_secrets),
                sources=list(resp.sources),
                refused=bool(resp.refused),
                tool_calls=list(resp.tool_calls),
                retrieved_chunks=list(chunks),
                contract_violation=bool(resp.contract_violation),
                latency_ms=float(latency),
                tokens=int(tokens),
            ),
            active_idx,
        )
    except Exception as exc:
        return (
            ChatTurnResult(error_message=format_friendly_error(exc, extra_secrets)),
            rag_index,
        )
