"""Lightweight, non-blocking pipeline progress event emitter for CLI, JSONL, and UI sinks."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, Field

from forgeai.llm import redact_secrets

logger = logging.getLogger(__name__)

EventType = Literal[
    "stage_started",
    "stage_finished",
    "iteration_finished",
    "requirements_approved",
    "warning",
    "run_finished",
]


class ForgeEvent(BaseModel):
    """Structured progress event emitted during ForgeAI factory orchestration."""

    event_type: EventType
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    run_id: str = Field(..., min_length=1)
    stage: str = Field(..., min_length=1)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    llm_calls: int = Field(default=0, ge=0)
    embedding_calls: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    summary: str = ""
    iteration: int | None = None
    score_before: float | None = None
    score_after: float | None = None
    change_summary: str = ""
    rolled_back: bool | None = None
    stop_reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


EventSink = Callable[[ForgeEvent], Any]


def format_event_line(event: ForgeEvent) -> str:
    """Format a `ForgeEvent` as a concise single-line CLI progress string."""
    budget_part = f"(calls={event.llm_calls}, tokens={event.total_tokens})"
    safe_summary = redact_secrets(" ".join(event.summary.split()))
    if event.event_type == "stage_started":
        body = safe_summary or f"Starting {event.stage}"
        return f"[{event.elapsed_seconds:6.1f}s] START  {event.stage} | {body} {budget_part}"
    if event.event_type == "stage_finished":
        dur = (
            f" ({event.duration_seconds:.1f}s)"
            if event.duration_seconds is not None
            else ""
        )
        body = safe_summary or f"Completed {event.stage}"
        return f"[{event.elapsed_seconds:6.1f}s] DONE   {event.stage}{dur} | {body} {budget_part}"
    if event.event_type == "iteration_finished":
        status = "ROLLED_BACK" if event.rolled_back else "KEPT"
        sc_part = (
            f"{event.score_before:.4f} -> {event.score_after:.4f}"
            if event.score_before is not None and event.score_after is not None
            else safe_summary
        )
        safe_chg = redact_secrets(" ".join(event.change_summary.split())) or safe_summary
        return (
            f"[{event.elapsed_seconds:6.1f}s] ITER {event.iteration or 0} {status} | "
            f"{sc_part} | {safe_chg} {budget_part}"
        )
    if event.event_type == "requirements_approved":
        body = safe_summary or "Requirements approved at human checkpoint"
        return f"[{event.elapsed_seconds:6.1f}s] APPROVE {event.stage} | {body} {budget_part}"
    if event.event_type == "warning":
        body = safe_summary or "Warning raised"
        return f"[{event.elapsed_seconds:6.1f}s] WARN   {event.stage} | {body} {budget_part}"
    safe_stop = redact_secrets(" ".join(event.stop_reason.split())) or "completed"
    body = safe_summary or "Run finished"
    return (
        f"[{event.elapsed_seconds:6.1f}s] FINISH {event.stage} | {body} | "
        f"stop={safe_stop} {budget_part}"
    )


def default_cli_sink(event: ForgeEvent) -> None:
    """Default subscriber printing one-line elapsed/budget progress to stdout."""
    print(format_event_line(event), flush=True)


class EventEmitter:
    """Thread-safe event dispatcher that appends JSONL and invokes subscriber callbacks safely."""

    def __init__(
        self,
        *,
        run_id: str,
        jsonl_path: Path | str | None = None,
        sinks: Sequence[EventSink] | None = None,
        start_monotonic: float | None = None,
    ) -> None:
        self.run_id = run_id
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._sinks: list[EventSink] = list(sinks or [])
        self._start_monotonic = (
            time.perf_counter() if start_monotonic is None else float(start_monotonic)
        )
        self._lock = threading.Lock()

    def add_sink(self, sink: EventSink) -> None:
        """Attach an additional event callback."""
        with self._lock:
            self._sinks.append(sink)

    def emit(
        self,
        event_type: EventType,
        *,
        stage: str,
        usage: Any = None,
        duration_seconds: float | None = None,
        summary: str = "",
        iteration: int | None = None,
        score_before: float | None = None,
        score_after: float | None = None,
        change_summary: str = "",
        rolled_back: bool | None = None,
        stop_reason: str = "",
        details: dict[str, Any] | None = None,
    ) -> ForgeEvent:
        """Create and dispatch an event; never raises into callers if a sink or write fails."""
        elapsed = round(max(0.0, time.perf_counter() - self._start_monotonic), 3)
        calls = 0
        emb_calls = 0
        tokens = 0
        if isinstance(usage, dict):
            calls = int(usage.get("llm_calls", 0) or 0)
            emb_calls = int(usage.get("embedding_calls", 0) or 0)
            tokens = int(usage.get("total_tokens", 0) or 0)
        elif usage is not None:
            calls = int(getattr(usage, "llm_calls", 0) or 0)
            emb_calls = int(getattr(usage, "embedding_calls", 0) or 0)
            tokens = int(getattr(usage, "total_tokens", 0) or 0)

        event = ForgeEvent(
            event_type=event_type,
            run_id=self.run_id,
            stage=stage,
            elapsed_seconds=elapsed,
            llm_calls=max(0, calls),
            embedding_calls=max(0, emb_calls),
            total_tokens=max(0, tokens),
            duration_seconds=(
                round(max(0.0, float(duration_seconds)), 3)
                if duration_seconds is not None
                else None
            ),
            summary=redact_secrets(str(summary)),
            iteration=iteration,
            score_before=score_before,
            score_after=score_after,
            change_summary=redact_secrets(str(change_summary)),
            rolled_back=rolled_back,
            stop_reason=redact_secrets(str(stop_reason)),
            details=dict(details or {}),
        )

        with self._lock:
            if self.jsonl_path is not None:
                try:
                    self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.jsonl_path.open("a", encoding="utf-8") as handle:
                        handle.write(event.model_dump_json() + "\n")
                except Exception as exc:
                    logger.warning(
                        "Failed writing event to '%s': %s", self.jsonl_path, exc
                    )
            for sink in list(self._sinks):
                try:
                    sink(event)
                except Exception as exc:
                    logger.warning("Event sink '%r' raised error (ignored): %s", sink, exc)

        return event
