"""Phase 8 LangGraph end-to-end orchestration with per-stage persistence and resume."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from forgeai.config import ForgeConfig
from forgeai.events import EventEmitter, EventSink, default_cli_sink
from forgeai.llm import BudgetExceededError, LLMClient, redact_secrets, run_bounded
from forgeai.rag import (
    DocInventory,
    RAGIndex,
    build_inventory,
    portable_docs_root,
    resolve_docs_dir,
)
from forgeai.runner import run_agent
from forgeai.schemas import (
    AgentDefinition,
    AgentResponse,
    BaselinesSummary,
    BudgetUsage,
    CaseResult,
    EvalCase,
    EvalSplitInfo,
    HoldoutResultsRecord,
    IterationChange,
    IterationLog,
    OptimizerSummaryRecord,
    RejectedPatchRecord,
    RepeatEvalStats,
    Requirements,
)
from forgeai.stages.evalgen import BucketDropStats, EvalDropLog, generate_evals, split_eval_set
from forgeai.stages.generator import degrade_agent_v0, generate_agent
from forgeai.stages.groundability import GroundabilityReport, run_groundability
from forgeai.stages.intake import run_intake
from forgeai.stages.judge import EvalSummary, build_eval_summary, evaluate_cases
from forgeai.stages.optimizer import (
    HARD_MAX_ITERATIONS,
    HoldoutLeakageError,
    _compute_bucket_deltas,
    agents_behaviorally_equivalent,
    can_reuse_case_result,
    check_prompt_invariants,
    classify_failures,
    make_rejected_patch_record,
    propose_non_repeating_patch,
    propose_targeted_patch,
)
from forgeai.stages.report import generate_report
from forgeai.tools.registry import build_default_registry

logger = logging.getLogger(__name__)


class RunCancelledError(RuntimeError):
    """Raised between pipeline nodes when cooperative cancellation is requested."""


class PipelineGraphState(TypedDict, total=False):
    """LangGraph state shared across ForgeAI factory nodes."""

    run_id: str
    run_dir: str
    brief: str
    docs_dir: str
    auto: bool
    approve: bool
    approval_mode: Literal["cli", "ui"]
    hard_evals: bool
    degraded_start: bool
    include_baselines: bool
    baselines_threshold: float
    baselines: BaselinesSummary | None
    max_iter: int
    current_iteration: int
    consecutive_non_improving: int
    budget_exhausted: bool
    stop_reason: str
    completed_nodes: list[str]
    index_chunk_size: int
    index_chunk_overlap: int

    inventory: DocInventory
    requirements: Requirements
    groundability: GroundabilityReport
    agent_versions: list[AgentDefinition]
    current_agent: AgentDefinition
    candidate_agent: AgentDefinition | None
    pending_patch: dict[str, Any] | None
    tried_signatures: list[str]
    evals: list[EvalCase]
    drop_log: EvalDropLog
    latest_responses: list[dict[str, Any]]
    results_by_iteration: dict[int, list[CaseResult]]
    baseline_summary: EvalSummary | None
    current_summary: EvalSummary | None
    logs: list[IterationLog]
    rejected_patch_memory: list[RejectedPatchRecord]
    repeat_detected_count: int
    gen_audit: dict[str, Any] | None
    report_markdown: str
    prior_usage: dict[str, Any]
    holdout_frac: float
    no_holdout: bool
    repeat_eval: int
    eval_split: EvalSplitInfo
    dev_evals: list[EvalCase]
    holdout_evals: list[EvalCase]
    holdout_record: HoldoutResultsRecord | None
    repeat_eval_stats: RepeatEvalStats | None
    prev_eval_agent: AgentDefinition | None
    reused_case_results: dict[str, Any]
    stage_profile: list[dict[str, Any]]


class FactoryRunResult(BaseModel):
    """Structured return object from an end-to-end `run_factory()` execution."""

    run_id: str
    run_dir: Path
    requirements: Requirements
    groundability: GroundabilityReport
    final_agent: AgentDefinition
    agent_versions: list[AgentDefinition]
    evals: list[EvalCase]
    drop_log: EvalDropLog
    final_summary: EvalSummary
    logs: list[IterationLog]
    stop_reason: str
    report_path: Path
    eval_split: EvalSplitInfo | None = None
    holdout_record: HoldoutResultsRecord | None = None
    repeat_eval_stats: RepeatEvalStats | None = None
    baselines: BaselinesSummary | None = None
    degraded_start: bool = False
    hard_evals: bool = False


class _PendingPatchRecord(BaseModel):
    """Serializable checkpoint of an active optimizer candidate patch."""

    patch_type: str
    target: str
    before: str
    after: str
    rationale: str
    signature: str
    category: str = ""
    repeat_detected: bool = False
    failures_addressed: list[str] = Field(default_factory=list)
    calls_before: int = 0
    tokens_before: int = 0


def _sanitize_run_id(raw_name: str | None, runs_dir: Path) -> str:
    if raw_name is None or not raw_name.strip():
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return f"forge-{ts}"
    cleaned = raw_name.strip()
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or cleaned.startswith("."):
        raise ValueError(f"Unsafe run_name '{raw_name}': path separators or '..' are disallowed.")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", cleaned):
        raise ValueError(
            f"Invalid run_name '{raw_name}': use alphanumeric characters, '.', '_', or '-'."
        )
    resolved_parent = (runs_dir / cleaned).resolve().parent
    if resolved_parent != runs_dir.resolve():
        raise ValueError(f"run_name '{raw_name}' escapes runs_dir '{runs_dir}'.")
    return cleaned


def _all_cases_passed(summary: EvalSummary | None) -> bool:
    if summary is None or not summary.results:
        return True
    return all(
        r.failure_category is None
        and r.scores.grounded
        and r.scores.correct
        and r.scores.refusal_ok
        for r in summary.results
    )


def route_after_judge(state: dict[str, Any] | PipelineGraphState) -> str:
    """Conditional LangGraph edge deciding whether to optimize again or write final report."""
    if bool(state.get("budget_exhausted", False)):
        return "report"

    if str(state.get("stop_reason", "")) == "no_new_patch_candidate":
        return "report"

    current_it = int(state.get("current_iteration", 0))
    effective_max = min(max(int(state.get("max_iter", HARD_MAX_ITERATIONS)), 0), HARD_MAX_ITERATIONS)
    if current_it >= effective_max:
        return "report"

    if int(state.get("consecutive_non_improving", 0)) >= 2:
        return "report"

    summary: EvalSummary | None = state.get("current_summary")
    if _all_cases_passed(summary):
        return "report"

    return "optimize"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _add_usage(prior: dict[str, Any] | None, session: BudgetUsage | None) -> dict[str, Any]:
    p = prior or {}
    s = session.model_dump(mode="json") if session is not None else {}
    return {
        "llm_calls": int(p.get("llm_calls", 0)) + int(s.get("llm_calls", 0)),
        "embedding_calls": int(p.get("embedding_calls", 0)) + int(s.get("embedding_calls", 0)),
        "input_tokens": int(p.get("input_tokens", 0)) + int(s.get("input_tokens", 0)),
        "output_tokens": int(p.get("output_tokens", 0)) + int(s.get("output_tokens", 0)),
        "total_tokens": int(p.get("total_tokens", 0)) + int(s.get("total_tokens", 0)),
        "elapsed_seconds": round(
            float(p.get("elapsed_seconds", 0.0)) + float(s.get("elapsed_seconds", 0.0)), 3
        ),
        "cache_hits": int(p.get("cache_hits", 0)) + int(s.get("cache_hits", 0)),
    }


def _serialize_checkpoint(
    state: PipelineGraphState,
    config: ForgeConfig,
    session_usage: BudgetUsage | None = None,
) -> dict[str, Any]:
    req: Requirements | None = state.get("requirements")
    ground: GroundabilityReport | None = state.get("groundability")
    inv: DocInventory | None = state.get("inventory")
    cur_agent: AgentDefinition | None = state.get("current_agent")
    cand_agent: AgentDefinition | None = state.get("candidate_agent")
    prev_eval_agent: AgentDefinition | None = state.get("prev_eval_agent")
    drop_log: EvalDropLog | None = state.get("drop_log")
    baseline_sum: EvalSummary | None = state.get("baseline_summary")
    current_sum: EvalSummary | None = state.get("current_summary")
    eval_split: EvalSplitInfo | None = state.get("eval_split")
    holdout_rec: HoldoutResultsRecord | None = state.get("holdout_record")
    repeat_stats: RepeatEvalStats | None = state.get("repeat_eval_stats")

    return {
        "schema_version": 1,
        "run_id": state.get("run_id"),
        "brief": state.get("brief"),
        "docs_dir": state.get("docs_dir"),
        "auto": bool(state.get("auto", False)),
        "approve": bool(state.get("approve", False)),
        "approval_mode": state.get("approval_mode", "cli"),
        "hard_evals": bool(state.get("hard_evals", False)),
        "degraded_start": bool(state.get("degraded_start", False)),
        "include_baselines": bool(state.get("include_baselines", False)),
        "baselines_threshold": float(
            state.get("baselines_threshold", config.baseline_discrimination_threshold)
        ),
        "baselines": (
            state["baselines"].model_dump(mode="json")
            if state.get("baselines") is not None
            else None
        ),
        "max_iter": int(state.get("max_iter", HARD_MAX_ITERATIONS)),
        "holdout_frac": float(state.get("holdout_frac", config.holdout_frac)),
        "no_holdout": bool(state.get("no_holdout", config.no_holdout)),
        "repeat_eval": int(state.get("repeat_eval", config.repeat_eval)),
        "current_iteration": int(state.get("current_iteration", 0)),
        "consecutive_non_improving": int(state.get("consecutive_non_improving", 0)),
        "budget_exhausted": bool(state.get("budget_exhausted", False)),
        "stop_reason": state.get("stop_reason", ""),
        "completed_nodes": list(state.get("completed_nodes", [])),
        "index_chunk_size": int(state.get("index_chunk_size", 500)),
        "index_chunk_overlap": int(state.get("index_chunk_overlap", 50)),
        "tried_signatures": list(state.get("tried_signatures", [])),
        "inventory": inv.model_dump(mode="json") if inv is not None else None,
        "requirements": req.model_dump(mode="json") if req is not None else None,
        "groundability": ground.model_dump(mode="json") if ground is not None else None,
        "agent_versions": [a.model_dump(mode="json") for a in state.get("agent_versions", [])],
        "current_agent": cur_agent.model_dump(mode="json") if cur_agent is not None else None,
        "candidate_agent": cand_agent.model_dump(mode="json") if cand_agent is not None else None,
        "prev_eval_agent": prev_eval_agent.model_dump(mode="json") if prev_eval_agent is not None else None,
        "reused_case_results": dict(state.get("reused_case_results") or {}),
        "stage_profile": list(state.get("stage_profile", [])),
        "pending_patch": state.get("pending_patch"),
        "evals": [c.model_dump(mode="json") for c in state.get("evals", [])],
        "eval_split": eval_split.model_dump(mode="json") if eval_split is not None else None,
        "dev_evals": [c.model_dump(mode="json") for c in state.get("dev_evals", [])],
        "holdout_evals": [c.model_dump(mode="json") for c in state.get("holdout_evals", [])],
        "holdout_record": holdout_rec.model_dump(mode="json") if holdout_rec is not None else None,
        "repeat_eval_stats": repeat_stats.model_dump(mode="json") if repeat_stats is not None else None,
        "drop_log": drop_log.model_dump(mode="json") if drop_log is not None else None,
        "latest_responses": list(state.get("latest_responses", [])),
        "results_by_iteration": {
            str(k): [r.model_dump(mode="json") for r in v]
            for k, v in state.get("results_by_iteration", {}).items()
        },
        "baseline_summary": baseline_sum.model_dump(mode="json") if baseline_sum is not None else None,
        "current_summary": current_sum.model_dump(mode="json") if current_sum is not None else None,
        "logs": [entry.model_dump(mode="json") for entry in state.get("logs", [])],
        "rejected_patch_memory": [
            r.model_dump(mode="json") if hasattr(r, "model_dump") else dict(r)
            for r in state.get("rejected_patch_memory", [])
        ],
        "repeat_detected_count": int(state.get("repeat_detected_count", 0)),
        "gen_audit": state.get("gen_audit"),
        "cumulative_usage": _add_usage(state.get("prior_usage"), session_usage),
        "safe_config": config.to_safe_dict(),
    }


def _load_checkpoint(checkpoint_path: Path) -> PipelineGraphState:
    if not checkpoint_path.is_file():
        raise RuntimeError(f"Cannot resume: checkpoint not found at '{checkpoint_path}'.")
    try:
        raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Cannot resume: checkpoint at '{checkpoint_path}' is corrupted JSON: {exc}"
        ) from exc
    if not isinstance(raw, dict) or "completed_nodes" not in raw:
        raise RuntimeError(f"Cannot resume: invalid checkpoint structure in '{checkpoint_path}'.")

    try:
        state: PipelineGraphState = {
            "run_id": str(raw["run_id"]),
            "run_dir": str(checkpoint_path.parent),
            "brief": str(raw.get("brief") or ""),
            "docs_dir": str(raw.get("docs_dir") or ""),
            "auto": bool(raw.get("auto", False)),
            "approve": bool(raw.get("approve", False)),
            "approval_mode": "ui" if raw.get("approval_mode") == "ui" else "cli",
            "hard_evals": bool(raw.get("hard_evals", False)),
            "degraded_start": bool(raw.get("degraded_start", False)),
            "include_baselines": bool(raw.get("include_baselines", False)),
            "baselines_threshold": float(raw.get("baselines_threshold", 0.20)),
            "max_iter": int(raw.get("max_iter", HARD_MAX_ITERATIONS)),
            "holdout_frac": float(raw.get("holdout_frac", 0.25)),
            "no_holdout": bool(raw.get("no_holdout", False)),
            "repeat_eval": int(raw.get("repeat_eval", 1)),
            "current_iteration": int(raw.get("current_iteration", 0)),
            "consecutive_non_improving": int(raw.get("consecutive_non_improving", 0)),
            "budget_exhausted": bool(raw.get("budget_exhausted", False)),
            "stop_reason": str(raw.get("stop_reason", "")),
            "completed_nodes": list(raw.get("completed_nodes", [])),
            "index_chunk_size": int(raw.get("index_chunk_size", 500)),
            "index_chunk_overlap": int(raw.get("index_chunk_overlap", 50)),
            "tried_signatures": list(raw.get("tried_signatures", [])),
            "latest_responses": list(raw.get("latest_responses", [])),
            "reused_case_results": dict(raw.get("reused_case_results") or {}),
            "stage_profile": list(raw.get("stage_profile") or []),
            "gen_audit": raw.get("gen_audit"),
            "pending_patch": raw.get("pending_patch"),
            "prior_usage": dict(raw.get("cumulative_usage") or {}),
        }
        if raw.get("inventory") is not None:
            state["inventory"] = DocInventory.model_validate(raw["inventory"])
        if raw.get("requirements") is not None:
            state["requirements"] = Requirements.model_validate(raw["requirements"])
        if raw.get("groundability") is not None:
            state["groundability"] = GroundabilityReport.model_validate(raw["groundability"])
        if raw.get("agent_versions"):
            state["agent_versions"] = [
                AgentDefinition.model_validate(item) for item in raw["agent_versions"]
            ]
        if raw.get("current_agent") is not None:
            state["current_agent"] = AgentDefinition.model_validate(raw["current_agent"])
        if raw.get("candidate_agent") is not None:
            state["candidate_agent"] = AgentDefinition.model_validate(raw["candidate_agent"])
        if raw.get("prev_eval_agent") is not None:
            state["prev_eval_agent"] = AgentDefinition.model_validate(raw["prev_eval_agent"])
        else:
            state["prev_eval_agent"] = state.get("current_agent")
        if raw.get("evals"):
            state["evals"] = [EvalCase.model_validate(c) for c in raw["evals"]]
        if raw.get("eval_split") is not None:
            state["eval_split"] = EvalSplitInfo.model_validate(raw["eval_split"])
        if "dev_evals" in raw:
            state["dev_evals"] = [EvalCase.model_validate(c) for c in (raw.get("dev_evals") or [])]
        else:
            state["dev_evals"] = list(state.get("evals", []))
        if "holdout_evals" in raw:
            state["holdout_evals"] = [
                EvalCase.model_validate(c) for c in (raw.get("holdout_evals") or [])
            ]
        else:
            state["holdout_evals"] = []
        if raw.get("holdout_record") is not None:
            state["holdout_record"] = HoldoutResultsRecord.model_validate(raw["holdout_record"])
        else:
            state["holdout_record"] = None
        if raw.get("repeat_eval_stats") is not None:
            state["repeat_eval_stats"] = RepeatEvalStats.model_validate(raw["repeat_eval_stats"])
        else:
            state["repeat_eval_stats"] = None
        if raw.get("baselines") is not None:
            state["baselines"] = BaselinesSummary.model_validate(raw["baselines"])
        else:
            state["baselines"] = None
        if raw.get("drop_log") is not None:
            state["drop_log"] = EvalDropLog.model_validate(raw["drop_log"])
        res_map: dict[int, list[CaseResult]] = {}
        for k_str, vals in (raw.get("results_by_iteration") or {}).items():
            res_map[int(k_str)] = [CaseResult.model_validate(r) for r in vals]
        state["results_by_iteration"] = res_map
        if raw.get("baseline_summary") is not None:
            state["baseline_summary"] = EvalSummary.model_validate(raw["baseline_summary"])
        if raw.get("current_summary") is not None:
            state["current_summary"] = EvalSummary.model_validate(raw["current_summary"])
        if raw.get("logs"):
            state["logs"] = [IterationLog.model_validate(x) for x in raw["logs"]]
        else:
            state["logs"] = []
        if raw.get("rejected_patch_memory"):
            state["rejected_patch_memory"] = [
                RejectedPatchRecord.model_validate(x) for x in raw["rejected_patch_memory"]
            ]
        else:
            state["rejected_patch_memory"] = []
        state["repeat_detected_count"] = int(raw.get("repeat_detected_count", 0))
    except Exception as exc:
        raise RuntimeError(
            f"Cannot resume: checkpoint validation failed in '{checkpoint_path}': {exc}"
        ) from exc

    return state


def _route_on_start(state: PipelineGraphState, *, resume: bool) -> str:
    if not resume:
        return "intake"
    completed = set(state.get("completed_nodes", []))
    if "report" in completed:
        return END
    if "intake" not in completed:
        return "intake"
    if "groundability" not in completed:
        return "groundability"
    if "generate" not in completed:
        return "generate"
    if "evalgen" not in completed:
        return "evalgen"
    if state.get("budget_exhausted"):
        return "report"
    it = int(state.get("current_iteration", 0))
    if f"run_evals:{it}" not in completed:
        return "run_evals"
    if f"judge:{it}" not in completed:
        return "judge"
    nxt = route_after_judge(state)
    if nxt == "report":
        has_holdout_work = bool(state.get("holdout_evals")) or int(state.get("repeat_eval", 1)) > 1
        if "eval_holdout" not in completed and has_holdout_work and not state.get("budget_exhausted"):
            return "eval_holdout"
    return nxt


def _derive_stop_reason(state: PipelineGraphState) -> str:
    existing = str(state.get("stop_reason") or "").strip()
    if existing:
        return existing
    if bool(state.get("budget_exhausted")):
        return "Budget exhausted."
    effective_max = min(max(int(state.get("max_iter", HARD_MAX_ITERATIONS)), 0), HARD_MAX_ITERATIONS)
    summary: EvalSummary | None = state.get("current_summary")
    if _all_cases_passed(summary) and summary is not None and summary.results:
        return "Zero failures remaining."
    if int(state.get("consecutive_non_improving", 0)) >= 2:
        return "Early stop after 2 consecutive non-improving iterations."
    if effective_max == 0:
        return "Optimization skipped (max_iter=0)."
    if int(state.get("current_iteration", 0)) >= effective_max:
        return f"Reached iteration limit ({effective_max})."
    return "Completed ForgeAI factory run."


def run_factory(
    *,
    brief: str,
    docs_dir: Path | str,
    run_name: str | None = None,
    auto: bool = False,
    approve: bool = False,
    approval_mode: Literal["cli", "ui"] = "cli",
    max_iter: int = HARD_MAX_ITERATIONS,
    resume: bool = False,
    no_cache: bool = False,
    holdout_frac: float | None = None,
    no_holdout: bool | None = None,
    repeat_eval: int | None = None,
    hard_evals: bool = False,
    degrade_start: bool = False,
    include_baselines: bool = False,
    baselines_threshold: float | None = None,
    repeat_scorer: Callable[[AgentDefinition, list[EvalCase]], EvalSummary] | None = None,
    config: ForgeConfig | None = None,
    llm_client: LLMClient | None = None,
    eval_targets: dict[str, int] | None = None,
    eval_minimums: dict[str, int] | None = None,
    groundability_threshold: float = 0.74,
    oos_similarity_threshold: float = 0.78,
    regression_tolerance: float = 0.05,
    inject_crash_at: str | None = None,
    input_fn: Callable[[str], str] | None = None,
    answer_provider: Callable[[list[str]], Sequence[str] | dict[str, str]] | None = None,
    approval_fn: Callable[[Requirements], Requirements] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_event: EventSink | None = None,
    print_progress: bool = True,
    case_reuse: bool = True,
) -> FactoryRunResult:
    """Execute the full LangGraph ForgeAI pipeline from brief + docs through report."""
    active_config = config or ForgeConfig.from_env(bypass_cache=no_cache)
    if no_cache and not active_config.bypass_cache:
        active_config = active_config.model_copy(update={"bypass_cache": True})
    eff_holdout_frac = active_config.holdout_frac if holdout_frac is None else float(holdout_frac)
    eff_no_holdout = active_config.no_holdout if no_holdout is None else bool(no_holdout)
    eff_repeat_eval = active_config.repeat_eval if repeat_eval is None else int(repeat_eval)
    if not (0.0 <= eff_holdout_frac <= 0.5):
        raise ValueError(f"holdout_frac must be in [0.0, 0.5], got {eff_holdout_frac}")
    if not (1 <= eff_repeat_eval <= 20):
        raise ValueError(f"repeat_eval must be in [1, 20], got {eff_repeat_eval}")

    active_config.runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = _sanitize_run_id(run_name, active_config.runs_dir)
    run_dir = active_config.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.json"
    faiss_dir = run_dir / "faiss_index"

    client = llm_client or LLMClient(config=active_config)
    start_wall = time.perf_counter()
    started_at_iso = datetime.now(timezone.utc).isoformat()

    rag_holder: dict[str, RAGIndex | None] = {"index": None}

    if resume:
        initial_state = _load_checkpoint(checkpoint_path)
        if brief.strip():
            initial_state["brief"] = brief.strip()
        saved_inv = initial_state.get("inventory")
        saved_root = saved_inv.docs_root if saved_inv is not None else ""
        active_docs_dir = resolve_docs_dir(
            docs_dir if str(docs_dir).strip() else initial_state.get("docs_dir"),
            docs_root=saved_root or str(initial_state.get("docs_dir") or ""),
            run_dir=run_dir,
        )
        if active_docs_dir is None or not active_docs_dir.is_dir():
            fallback_hint = str(docs_dir).strip() or str(initial_state.get("docs_dir") or ".")
            raise FileNotFoundError(f"Documents directory not found for resume: '{fallback_hint}'.")
        runtime_docs_dir = active_docs_dir.resolve()
        initial_state["docs_dir"] = portable_docs_root(runtime_docs_dir)
        if repeat_eval is not None:
            initial_state["repeat_eval"] = eff_repeat_eval
        if faiss_dir.is_dir() and (faiss_dir / "index.faiss").is_file():
            rag_holder["index"] = RAGIndex.load(
                faiss_dir, embeddings=client, docs_dir=runtime_docs_dir
            )
    else:
        if not brief.strip():
            raise ValueError("Brief must be non-empty.")
        resolved_input_dir = resolve_docs_dir(docs_dir)
        if resolved_input_dir is None or not resolved_input_dir.is_dir():
            raise FileNotFoundError(f"Documents directory not found: '{docs_dir}'.")
        runtime_docs_dir = resolved_input_dir.resolve()
        inventory = build_inventory(runtime_docs_dir)
        initial_state = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "brief": brief.strip(),
            "docs_dir": portable_docs_root(runtime_docs_dir),
            "auto": bool(auto),
            "approve": bool(approve),
            "approval_mode": approval_mode,
            "hard_evals": bool(hard_evals),
            "degraded_start": bool(degrade_start),
            "include_baselines": bool(include_baselines),
            "baselines_threshold": float(
                active_config.baseline_discrimination_threshold
                if baselines_threshold is None
                else baselines_threshold
            ),
            "baselines": None,
            "max_iter": min(max(int(max_iter), 0), HARD_MAX_ITERATIONS),
            "holdout_frac": eff_holdout_frac,
            "no_holdout": eff_no_holdout,
            "repeat_eval": eff_repeat_eval,
            "current_iteration": 0,
            "consecutive_non_improving": 0,
            "budget_exhausted": False,
            "stop_reason": "",
            "completed_nodes": [],
            "index_chunk_size": 500,
            "index_chunk_overlap": 50,
            "tried_signatures": [],
            "inventory": inventory,
            "agent_versions": [],
            "evals": [],
            "dev_evals": [],
            "holdout_evals": [],
            "holdout_record": None,
            "repeat_eval_stats": None,
            "latest_responses": [],
            "results_by_iteration": {},
            "logs": [],
            "rejected_patch_memory": [],
            "repeat_detected_count": 0,
            "prior_usage": {},
            "prev_eval_agent": None,
            "reused_case_results": {},
            "stage_profile": [],
        }

    if "inventory" not in initial_state:
        initial_state["inventory"] = build_inventory(runtime_docs_dir)

    sinks: list[EventSink] = []
    if print_progress:
        sinks.append(default_cli_sink)
    if on_event is not None:
        sinks.append(on_event)
    emitter = EventEmitter(
        run_id=run_id,
        jsonl_path=run_dir / "events.jsonl",
        sinks=sinks,
        start_monotonic=start_wall,
    )

    def _begin_stage(
        state: PipelineGraphState,
        stage_name: str,
        *,
        summary: str = "",
        iteration: int | None = None,
    ) -> tuple[float, dict[str, Any]]:
        t0 = time.perf_counter()
        u0 = _add_usage(state.get("prior_usage"), client.usage)
        emitter.emit(
            "stage_started",
            stage=stage_name,
            usage=u0,
            summary=summary,
            iteration=iteration,
        )
        return t0, u0

    def _end_stage(
        state: PipelineGraphState,
        stage_name: str,
        t0: float,
        u0: dict[str, Any],
        *,
        summary: str = "",
        iteration: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        dur = max(0.0, time.perf_counter() - t0)
        u1 = _add_usage(state.get("prior_usage"), client.usage)
        d_calls = max(0, int(u1["llm_calls"]) - int(u0["llm_calls"]))
        d_emb = max(0, int(u1["embedding_calls"]) - int(u0["embedding_calls"]))
        d_tok = max(0, int(u1["total_tokens"]) - int(u0["total_tokens"]))
        prof = list(state.get("stage_profile", []))
        prof.append(
            {
                "stage": stage_name,
                "iteration": iteration,
                "duration_seconds": round(dur, 3),
                "llm_calls": d_calls,
                "embedding_calls": d_emb,
                "total_tokens": d_tok,
                "summary": summary,
            }
        )
        emitter.emit(
            "stage_finished",
            stage=stage_name,
            usage=u1,
            duration_seconds=dur,
            summary=summary,
            iteration=iteration,
            details=details,
        )
        return prof

    def _save_state(state: PipelineGraphState) -> None:
        _write_json(checkpoint_path, _serialize_checkpoint(state, active_config, client.usage))

    def _ensure_index(state: PipelineGraphState, *, chunk_size: int = 500, chunk_overlap: int = 50) -> RAGIndex:
        idx = rag_holder["index"]
        if (
            idx is None
            or int(state.get("index_chunk_size", 500)) != chunk_size
            or int(state.get("index_chunk_overlap", 50)) != chunk_overlap
        ):
            idx = RAGIndex.from_directory(
                runtime_docs_dir,
                embeddings=client,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            idx.save(faiss_dir)
            rag_holder["index"] = idx
        return idx

    def _maybe_crash(node_name: str) -> None:
        if inject_crash_at == node_name:
            raise RuntimeError(f"Injected crash at node '{node_name}'.")
        if cancel_check is not None and cancel_check():
            u_cur = _add_usage(initial_state.get("prior_usage"), client.usage)
            emitter.emit(
                "warning",
                stage=node_name,
                usage=u_cur,
                summary=f"Run cancelled cleanly before stage '{node_name}'; checkpoint saved for resume.",
            )
            emitter.emit(
                "run_finished",
                stage="run",
                usage=u_cur,
                summary="Run cancelled between stages",
                stop_reason="Cancelled by user",
            )
            raise RunCancelledError(
                f"Run cancelled cleanly before stage '{node_name}'. Resume anytime with --resume."
            )

    # ---- Graph Nodes ----
    def intake_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("intake")
        t0, u0 = _begin_stage(state, "intake", summary="Extracting requirements & verifying inventory")
        inv = state["inventory"]
        for w in inv.warnings:
            emitter.emit("warning", stage="intake", usage=u0, summary=w)
        req = run_intake(
            brief=state["brief"],
            inventory=inv,
            llm_client=client,
            auto=bool(state.get("auto", False)),
            approve=bool(state.get("approve", False)),
            approval_mode=state.get("approval_mode", "cli"),
            input_fn=input_fn,
            answer_provider=answer_provider,
            approval_fn=approval_fn,
            out_path=run_dir / "requirements.json",
        )
        if bool(state.get("approve", False)) and req.approval is not None:
            emitter.emit(
                "requirements_approved",
                stage="intake",
                usage=_add_usage(state.get("prior_usage"), client.usage),
                summary=(
                    f"Requirements approved (mode={req.approval.mode}, "
                    f"edited={req.approval.edited})"
                ),
                details=req.approval.model_dump(mode="json"),
            )
        completed = list(state.get("completed_nodes", []))
        if "intake" not in completed:
            completed.append("intake")
        summary_msg = (
            f"extracted {len(req.must_answer)} must_answer, {len(req.must_refuse)} must_refuse, "
            f"{len(req.clarifications)} clarification(s)"
        )
        prof = _end_stage(state, "intake", t0, u0, summary=summary_msg)
        patch_state: dict[str, Any] = {
            "requirements": req,
            "completed_nodes": completed,
            "stage_profile": prof,
        }
        _save_state({**state, **patch_state})
        return patch_state

    def groundability_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("groundability")
        t0, u0 = _begin_stage(
            state, "groundability", summary="Building FAISS index & checking brief topic support"
        )
        idx = _ensure_index(state, chunk_size=500, chunk_overlap=50)
        updated_req, report = run_groundability(
            brief=state["brief"],
            requirements=state["requirements"],
            rag_index=idx,
            llm_client=client,
            similarity_threshold=groundability_threshold,
            out_path=run_dir / "groundability.json",
        )
        (run_dir / "requirements.json").write_text(
            updated_req.to_artifact_json(), encoding="utf-8"
        )
        completed = list(state.get("completed_nodes", []))
        if "groundability" not in completed:
            completed.append("groundability")
        if report.ungrounded_count > 0:
            emitter.emit(
                "warning",
                stage="groundability",
                usage=_add_usage(state.get("prior_usage"), client.usage),
                summary=f"{report.ungrounded_count} topic(s) ungrounded and moved to must_refuse",
            )
        summary_msg = (
            f"checked {len(report.topics)} topic(s): supported={report.supported_count}, "
            f"partial={report.partial_count}, ungrounded={report.ungrounded_count}"
        )
        prof = _end_stage(state, "groundability", t0, u0, summary=summary_msg)
        patch_state = {
            "requirements": updated_req,
            "groundability": report,
            "index_chunk_size": 500,
            "index_chunk_overlap": 50,
            "completed_nodes": completed,
            "stage_profile": prof,
        }
        _save_state({**state, **patch_state})
        return patch_state

    def generate_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("generate")
        t0, u0 = _begin_stage(state, "generate", summary="Generating agent definition & tool bindings")
        docs_path = runtime_docs_dir
        inv = state["inventory"]
        registry = build_default_registry(docs_dir=docs_path, csv_paths=inv.csv_paths)
        audit_path = run_dir / "generation_audit.json"
        agent = generate_agent(
            brief=state["brief"],
            requirements=state["requirements"],
            inventory=inv,
            llm_client=client,
            registry=registry,
            out_path=run_dir / "agent_v0.yaml",
            audit_out_path=audit_path,
        )
        gen_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else None
        if bool(state.get("degraded_start", False)):
            agent = degrade_agent_v0(agent)
            (run_dir / "agent_v0.yaml").write_text(agent.to_yaml(), encoding="utf-8")
            if isinstance(gen_audit, dict):
                gen_audit["degraded_start"] = True
                audit_path.write_text(
                    json.dumps(gen_audit, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            emitter.emit(
                "warning",
                stage="generate",
                usage=_add_usage(state.get("prior_usage"), client.usage),
                summary="Applied --degrade-start to agent_v0 (artificially weakened start for optimizer demo)",
            )

        # Align saved FAISS index to the agent's chosen chunk parameters
        chunk_sz = agent.retrieval.chunk_size
        chunk_ov = agent.retrieval.chunk_overlap
        if (
            chunk_sz != int(state.get("index_chunk_size", 500))
            or chunk_ov != int(state.get("index_chunk_overlap", 50))
        ):
            _ensure_index(state, chunk_size=chunk_sz, chunk_overlap=chunk_ov)

        completed = list(state.get("completed_nodes", []))
        if "generate" not in completed:
            completed.append("generate")
        summary_msg = (
            f"generated '{agent.name}' ({agent.version}), tools={agent.tools or 'none'}, "
            f"top_k={agent.retrieval.top_k}"
        )
        prof = _end_stage(state, "generate", t0, u0, summary=summary_msg)
        patch_state = {
            "current_agent": agent,
            "agent_versions": [agent],
            "index_chunk_size": chunk_sz,
            "index_chunk_overlap": chunk_ov,
            "gen_audit": gen_audit,
            "completed_nodes": completed,
            "stage_profile": prof,
        }
        _save_state({**state, **patch_state})
        return patch_state

    def evalgen_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("evalgen")
        t0, u0 = _begin_stage(state, "evalgen", summary="Generating and validating stratified eval set")
        cur_agent = state["current_agent"]
        idx = _ensure_index(
            state,
            chunk_size=cur_agent.retrieval.chunk_size,
            chunk_overlap=cur_agent.retrieval.chunk_overlap,
        )
        completed = list(state.get("completed_nodes", []))
        try:
            gen_res = generate_evals(
                brief=state["brief"],
                requirements=state["requirements"],
                rag_index=idx,
                llm_client=client,
                inventory=state["inventory"],
                targets=eval_targets,
                minimums=eval_minimums,
                oos_similarity_threshold=oos_similarity_threshold,
                strict_minimums=False,
                hard_evals=bool(state.get("hard_evals", False)),
                evals_out_path=run_dir / "evals.json",
                drop_log_out_path=run_dir / "evalgen_drop_log.json",
            )
            eff_ho_frac = float(state.get("holdout_frac", eff_holdout_frac))
            eff_no_ho = bool(state.get("no_holdout", eff_no_holdout))
            split_res = split_eval_set(
                gen_res.cases,
                holdout_frac=eff_ho_frac,
                seed=active_config.seed,
                no_holdout=eff_no_ho,
            )
            drop_log = gen_res.drop_log
            if split_res.split_info.warnings:
                merged_warnings = list(drop_log.warnings) + list(split_res.split_info.warnings)
                drop_log = drop_log.model_copy(update={"warnings": merged_warnings})
                _write_json(run_dir / "evalgen_drop_log.json", drop_log.model_dump(mode="json"))
            _write_json(run_dir / "eval_split.json", split_res.split_info.model_dump(mode="json"))
            for w in drop_log.warnings:
                emitter.emit(
                    "warning",
                    stage="evalgen",
                    usage=_add_usage(state.get("prior_usage"), client.usage),
                    summary=w,
                )
            if "evalgen" not in completed:
                completed.append("evalgen")
            summary_msg = (
                f"validated {len(gen_res.cases)} evals, dropped {drop_log.total_dropped} "
                f"(dev={len(split_res.dev_cases)}, holdout={len(split_res.holdout_cases)})"
            )
            prof = _end_stage(state, "evalgen", t0, u0, summary=summary_msg)
            patch_state: dict[str, Any] = {
                "evals": gen_res.cases,
                "dev_evals": split_res.dev_cases,
                "holdout_evals": split_res.holdout_cases,
                "eval_split": split_res.split_info,
                "drop_log": drop_log,
                "completed_nodes": completed,
                "stage_profile": prof,
            }
        except BudgetExceededError as exc:
            empty_drop = EvalDropLog(
                buckets={"answerable": BucketDropStats(), "out_of_scope": BucketDropStats(), "edge": BucketDropStats()},
                total_generated=0,
                total_kept=0,
                total_dropped=0,
                warnings=[f"Budget exhausted during evalgen: {exc}"],
            )
            empty_split = EvalSplitInfo(
                seed=active_config.seed,
                holdout_frac=float(state.get("holdout_frac", eff_holdout_frac)),
                no_holdout=bool(state.get("no_holdout", eff_no_holdout)),
                warnings=[f"Budget exhausted during evalgen before split: {exc}"],
            )
            _write_json(run_dir / "evals.json", [])
            _write_json(run_dir / "evalgen_drop_log.json", empty_drop.model_dump(mode="json"))
            _write_json(run_dir / "eval_split.json", empty_split.model_dump(mode="json"))
            if "evalgen" not in completed:
                completed.append("evalgen")
            emitter.emit(
                "warning",
                stage="evalgen",
                usage=_add_usage(state.get("prior_usage"), client.usage),
                summary=f"Budget exhausted during evalgen: {exc}",
            )
            prof = _end_stage(state, "evalgen", t0, u0, summary="evalgen halted on budget limit")
            patch_state = {
                "evals": [],
                "dev_evals": [],
                "holdout_evals": [],
                "eval_split": empty_split,
                "drop_log": empty_drop,
                "budget_exhausted": True,
                "stop_reason": f"Budget exhausted during evalgen: {exc}",
                "completed_nodes": completed,
                "stage_profile": prof,
            }
        _save_state({**state, **patch_state})
        return patch_state

    def run_evals_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("run_evals")
        it = int(state.get("current_iteration", 0))
        eval_pool = state.get("dev_evals") if "eval_split" in state else state.get("evals", [])
        t0, u0 = _begin_stage(
            state,
            "run_evals",
            iteration=it,
            summary=f"Evaluating iter {it} across {len(eval_pool)} dev case(s)",
        )
        active_agent = state.get("candidate_agent") or state["current_agent"]
        docs_path = runtime_docs_dir
        inv = state["inventory"]
        registry = build_default_registry(docs_dir=docs_path, csv_paths=inv.csv_paths)
        idx = _ensure_index(
            state,
            chunk_size=active_agent.retrieval.chunk_size,
            chunk_overlap=active_agent.retrieval.chunk_overlap,
        )

        # Resume partially executed cases within the same iteration if present
        responses_path = run_dir / f"responses_iter_{it}.json"
        prior_by_id: dict[str, dict[str, Any]] = {}
        for rec in state.get("latest_responses", []):
            if rec.get("iteration") == it and "case_id" in rec:
                prior_by_id[str(rec["case_id"])] = rec
        if not prior_by_id and responses_path.is_file():
            try:
                loaded_list = json.loads(responses_path.read_text(encoding="utf-8"))
                for rec in loaded_list:
                    if isinstance(rec, dict) and "case_id" in rec:
                        prior_by_id[str(rec["case_id"])] = rec
            except Exception:
                prior_by_id = {}

        records_by_id: dict[str, dict[str, Any]] = dict(prior_by_id)
        reused_map: dict[str, Any] = dict(state.get("reused_case_results") or {})
        budget_hit_msg = ""
        budget_hit = bool(state.get("budget_exhausted", False))

        prev_agent: AgentDefinition | None = state.get("prev_eval_agent")
        prev_sum: EvalSummary | None = state.get("current_summary")
        prev_res_by_id: dict[str, CaseResult] = (
            {r.case_id: r for r in prev_sum.results} if prev_sum is not None else {}
        )

        pending_cases: list[EvalCase] = []
        for case in eval_pool:
            if case.id in records_by_id or case.id in reused_map:
                continue
            if it >= 1 and case_reuse and not budget_hit:
                reusable, _reason = can_reuse_case_result(
                    prev_agent,
                    active_agent,
                    case,
                    prev_res_by_id.get(case.id),
                    rag_index=idx,
                )
                if reusable:
                    reused_map[case.id] = prev_res_by_id[case.id].model_dump(mode="json")
                    continue
            pending_cases.append(case)

        executed_count = 0
        if not budget_hit and pending_cases:
            workers = max(1, active_config.concurrency)
            if workers == 1:
                for case in pending_cases:
                    if budget_hit:
                        break
                    try:
                        resp = run_agent(
                            active_agent,
                            case.question,
                            rag_index=idx,
                            docs_dir=docs_path,
                            llm_client=client,
                            config=active_config,
                            registry=registry,
                            bypass_cache=active_config.bypass_cache,
                        )
                    except BudgetExceededError as exc:
                        budget_hit = True
                        budget_hit_msg = f"Budget exhausted during iteration {it} evaluation: {exc}"
                        break

                    rec = {
                        "iteration": it,
                        "case_id": case.id,
                        "response": resp.model_dump(mode="json"),
                    }
                    records_by_id[case.id] = rec
                    executed_count += 1
                    ordered_now = [
                        records_by_id[c.id] for c in eval_pool if c.id in records_by_id
                    ]
                    _write_json(responses_path, ordered_now)
                    _save_state({**state, "latest_responses": ordered_now, "reused_case_results": reused_map})
            else:
                def _run_one(
                    case: EvalCase,
                ) -> tuple[EvalCase, AgentResponse | None, BudgetExceededError | None]:
                    try:
                        resp = run_agent(
                            active_agent,
                            case.question,
                            rag_index=idx,
                            docs_dir=docs_path,
                            llm_client=client,
                            config=active_config,
                            registry=registry,
                            bypass_cache=active_config.bypass_cache,
                        )
                        return case, resp, None
                    except BudgetExceededError as exc:
                        return case, None, exc

                outcomes = run_bounded(pending_cases, _run_one, max_workers=workers)
                for case, resp, err in outcomes:
                    if err is not None:
                        budget_hit = True
                        if not budget_hit_msg:
                            budget_hit_msg = f"Budget exhausted during iteration {it} evaluation: {err}"
                        continue
                    if resp is not None:
                        records_by_id[case.id] = {
                            "iteration": it,
                            "case_id": case.id,
                            "response": resp.model_dump(mode="json"),
                        }
                        executed_count += 1

        records = [records_by_id[c.id] for c in eval_pool if c.id in records_by_id]
        _write_json(responses_path, records)
        completed = list(state.get("completed_nodes", []))
        tag = f"run_evals:{it}"
        if tag not in completed:
            completed.append(tag)

        if budget_hit_msg:
            emitter.emit(
                "warning",
                stage="run_evals",
                usage=_add_usage(state.get("prior_usage"), client.usage),
                summary=budget_hit_msg,
            )
        reused_count = len(reused_map)
        summary_msg = (
            f"iter {it}: evaluated {executed_count} case(s), reused {reused_count} cached case(s)"
        )
        prof = _end_stage(
            state,
            "run_evals",
            t0,
            u0,
            iteration=it,
            summary=summary_msg,
            details={"iteration": it, "executed_count": executed_count, "reused_count": reused_count},
        )
        patch_state: dict[str, Any] = {
            "latest_responses": records,
            "reused_case_results": reused_map,
            "completed_nodes": completed,
            "stage_profile": prof,
        }
        if budget_hit_msg:
            patch_state["budget_exhausted"] = True
            patch_state["stop_reason"] = budget_hit_msg
        _save_state({**state, **patch_state})
        return patch_state

    def judge_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("judge")
        it = int(state.get("current_iteration", 0))
        evals = state.get("dev_evals") if "eval_split" in state else state.get("evals", [])
        holdout_cases = list(state.get("holdout_evals") or [])
        t0, u0 = _begin_stage(
            state,
            "judge",
            iteration=it,
            summary=f"Judging iter {it} responses across {len(evals)} dev case(s)",
        )
        case_map = {c.id: c for c in evals}
        pairs: list[tuple[EvalCase, AgentResponse]] = []
        for rec in state.get("latest_responses", []):
            cid = str(rec.get("case_id", ""))
            case = case_map.get(cid)
            if case is None:
                continue
            resp = AgentResponse.model_validate(rec["response"])
            pairs.append((case, resp))

        budget_hit = bool(state.get("budget_exhausted", False))
        stop_reason = str(state.get("stop_reason", ""))

        fresh_by_id: dict[str, CaseResult] = {}
        if pairs:
            judge_client = None if budget_hit else client
            try:
                raw_sum = evaluate_cases(pairs, llm_client=judge_client)
                classified_fresh = classify_failures(
                    evals, raw_sum, llm_client=judge_client, forbidden_cases=holdout_cases
                )
            except BudgetExceededError as exc:
                budget_hit = True
                stop_reason = f"Budget exhausted during iteration {it} judging: {exc}"
                raw_sum = evaluate_cases(pairs, llm_client=None)
                classified_fresh = classify_failures(
                    evals, raw_sum, llm_client=None, forbidden_cases=holdout_cases
                )
            fresh_by_id = {r.case_id: r for r in classified_fresh.results}

        reused_raw = dict(state.get("reused_case_results") or {})
        ordered_pairs: list[tuple[EvalCase, CaseResult]] = []
        for case in evals:
            if case.id in fresh_by_id:
                ordered_pairs.append((case, fresh_by_id[case.id]))
            elif case.id in reused_raw:
                ordered_pairs.append((case, CaseResult.model_validate(reused_raw[case.id])))

        if ordered_pairs:
            classified = build_eval_summary(ordered_pairs)
        else:
            classified = EvalSummary(
                overall_score=0.0,
                pass_rate=0.0,
                grounded_rate=0.0,
                refusal_accuracy=0.0,
            )

        _write_json(
            run_dir / f"results_iter_{it}.json",
            [r.model_dump(mode="json") for r in classified.results],
        )

        res_by_iter = dict(state.get("results_by_iteration", {}))
        res_by_iter[it] = list(classified.results)

        completed = list(state.get("completed_nodes", []))
        tag = f"judge:{it}"
        if tag not in completed:
            completed.append(tag)

        patch_state: dict[str, Any] = {
            "results_by_iteration": res_by_iter,
            "completed_nodes": completed,
            "budget_exhausted": budget_hit,
            "stop_reason": stop_reason,
            "reused_case_results": {},
        }

        if it == 0:
            patch_state["baseline_summary"] = classified
            patch_state["current_summary"] = classified
            patch_state["candidate_agent"] = None
            patch_state["pending_patch"] = None
            patch_state["prev_eval_agent"] = state["current_agent"]
        else:
            prev_summary = state["current_summary"]
            assert prev_summary is not None
            cand_agent = state.get("candidate_agent") or state["current_agent"]
            raw_patch = state.get("pending_patch") or {}
            pending = _PendingPatchRecord.model_validate(raw_patch) if raw_patch else None

            score_before = prev_summary.overall_score
            score_after = classified.overall_score
            bucket_deltas = _compute_bucket_deltas(prev_summary, classified)
            regressed = [
                b
                for b, delta in bucket_deltas.items()
                if b in prev_summary.bucket_scores and delta < -regression_tolerance
            ]
            overall_dropped = score_after < score_before - 1e-6
            rolled_back = overall_dropped or bool(regressed)

            reason = pending.rationale if pending else f"Iteration {it} patch"
            if regressed:
                reason += f" | ROLLED BACK: bucket regression beyond tolerance in {regressed}."
            elif overall_dropped:
                reason += f" | ROLLED BACK: overall score dropped ({score_before:.4f} -> {score_after:.4f})."

            cum_now = _add_usage(state.get("prior_usage"), client.usage)
            calls_used = max(0, int(cum_now["llm_calls"]) - (pending.calls_before if pending else 0))
            tokens_used = max(0, int(cum_now["total_tokens"]) - (pending.tokens_before if pending else 0))
            log_entry = IterationLog(
                iteration=it,
                change=IterationChange(
                    type=pending.patch_type if pending else "patch",
                    target=pending.target if pending else "agent",
                    diff=(
                        f"{pending.before[:140]} -> {pending.after[:140]}"
                        if pending
                        else "candidate update"
                    ),
                ),
                reason=reason,
                failures_addressed=pending.failures_addressed if pending else [],
                score_before=score_before,
                score_after=score_after,
                bucket_deltas=bucket_deltas,
                rolled_back=rolled_back,
                repeat_detected=pending.repeat_detected if pending else False,
                cost={"calls": calls_used, "tokens": tokens_used},
            )
            logs = list(state.get("logs", [])) + [log_entry]
            _write_json(
                run_dir / "iteration_log.json",
                [entry.model_dump(mode="json") for entry in logs],
            )
            patch_state["logs"] = logs
            patch_state["candidate_agent"] = None
            patch_state["pending_patch"] = None

            rejected_mem = list(state.get("rejected_patch_memory", []))
            if rolled_back and pending is not None:
                from forgeai.stages.optimizer import StructuredPatch

                rejected_mem.append(
                    make_rejected_patch_record(
                        iteration=it,
                        category=pending.category,
                        patch=StructuredPatch(
                            type=pending.patch_type,
                            target=pending.target,
                            before=pending.before,
                            after=pending.after,
                            rationale=pending.rationale,
                            expected_effect="targeted fix",
                            signature=pending.signature,
                        ),
                        failures_addressed=pending.failures_addressed,
                    )
                )
            patch_state["rejected_patch_memory"] = rejected_mem
            _write_json(
                run_dir / "optimizer_summary.json",
                OptimizerSummaryRecord(
                    stop_reason=str(state.get("stop_reason") or ""),
                    rejected_patch_memory=rejected_mem,
                    repeat_detected_count=int(state.get("repeat_detected_count", 0)),
                ).model_dump(mode="json"),
            )

            consec = int(state.get("consecutive_non_improving", 0))
            if rolled_back:
                patch_state["consecutive_non_improving"] = consec + 1
                patch_state["prev_eval_agent"] = state["current_agent"]
            else:
                improved = (
                    score_after > score_before + 1e-6
                    or classified.pass_rate > prev_summary.pass_rate + 1e-6
                )
                patch_state["consecutive_non_improving"] = 0 if improved else (consec + 1)
                patch_state["current_agent"] = cand_agent
                patch_state["current_summary"] = classified
                patch_state["prev_eval_agent"] = cand_agent
                versions = list(state.get("agent_versions", [])) + [cand_agent]
                patch_state["agent_versions"] = versions

            chg_summary = (
                f"{log_entry.change.type} on {log_entry.change.target}: {reason[:120]}"
            )
            emitter.emit(
                "iteration_finished",
                stage="judge",
                usage=cum_now,
                iteration=it,
                score_before=score_before,
                score_after=score_after,
                change_summary=chg_summary,
                rolled_back=rolled_back,
            )

        prof = _end_stage(
            state,
            "judge",
            t0,
            u0,
            iteration=it,
            summary=f"iter {it}: dev score={classified.overall_score:.4f} (pass={classified.pass_rate:.4f})",
        )
        patch_state["stage_profile"] = prof
        _save_state({**state, **patch_state})
        return patch_state

    def optimize_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("optimize")
        next_iter = int(state.get("current_iteration", 0)) + 1
        t0, u0 = _begin_stage(
            state,
            "optimize",
            iteration=next_iter,
            summary=f"Planning targeted fix for iteration {next_iter}",
        )
        cur_agent = state["current_agent"]
        cur_summary = state["current_summary"]
        assert cur_summary is not None
        tried = set(state.get("tried_signatures", []))
        rejected_mem = list(state.get("rejected_patch_memory", []))
        repeat_count = int(state.get("repeat_detected_count", 0))
        cum_before = _add_usage(state.get("prior_usage"), client.usage)
        calls_before = int(cum_before["llm_calls"])
        tokens_before = int(cum_before["total_tokens"])

        dev_evals = list(state.get("dev_evals") if "eval_split" in state else state.get("evals", []))
        holdout_cases = list(state.get("holdout_evals") or [])
        if holdout_cases:
            ho_ids = {c.id for c in holdout_cases}
            leaked_ids = [r.case_id for r in cur_summary.results if r.case_id in ho_ids]
            if leaked_ids:
                raise HoldoutLeakageError(
                    f"Holdout case IDs present in optimize_node dev summary: {leaked_ids}"
                )

        try:
            client._check_budget()
            cand_opt, patch, repeat_detected, stopped_repeat = propose_non_repeating_patch(
                agent=cur_agent,
                requirements=state["requirements"],
                cases=dev_evals,
                results=cur_summary.results,
                llm_client=client,
                tried_signatures=tried,
                rejected_memory=rejected_mem,
                forbidden_cases=holdout_cases,
                propose_fn=propose_targeted_patch,
            )
        except BudgetExceededError as exc:
            emitter.emit(
                "warning",
                stage="optimize",
                usage=_add_usage(state.get("prior_usage"), client.usage),
                summary=f"Budget exhausted before iteration {next_iter}: {exc}",
            )
            prof = _end_stage(
                state,
                "optimize",
                t0,
                u0,
                iteration=next_iter,
                summary=f"iter {next_iter}: budget exhausted",
            )
            patch_state: dict[str, Any] = {
                "budget_exhausted": True,
                "stop_reason": f"Budget exhausted before iteration {next_iter}: {exc}",
                "candidate_agent": None,
                "pending_patch": None,
                "stage_profile": prof,
            }
            _save_state({**state, **patch_state})
            return patch_state

        if repeat_detected:
            repeat_count += 1
        if stopped_repeat or cand_opt is None:
            _write_json(
                run_dir / "optimizer_summary.json",
                OptimizerSummaryRecord(
                    stop_reason="no_new_patch_candidate",
                    rejected_patch_memory=rejected_mem,
                    repeat_detected_count=repeat_count,
                ).model_dump(mode="json"),
            )
            emitter.emit(
                "warning",
                stage="optimize",
                usage=_add_usage(state.get("prior_usage"), client.usage),
                summary=f"iter {next_iter}: stopped early (no_new_patch_candidate after repeat check)",
            )
            prof = _end_stage(
                state,
                "optimize",
                t0,
                u0,
                iteration=next_iter,
                summary=f"iter {next_iter}: no_new_patch_candidate",
            )
            patch_state = {
                "stop_reason": "no_new_patch_candidate",
                "repeat_detected_count": repeat_count,
                "candidate_agent": None,
                "pending_patch": None,
                "stage_profile": prof,
            }
            _save_state({**state, **patch_state})
            return patch_state

        cand_base = cand_opt
        from forgeai.stages.optimizer import _pick_top_failure_category

        failing = [r for r in cur_summary.results if r.failure_category is not None]
        top_cat_addressed = _pick_top_failure_category(failing)
        sig = patch.signature or f"{patch.target}:{patch.before[:40]}"
        tried.add(sig)
        failures_addressed = sorted({r.case_id for r in failing})

        cand_agent = cand_base.model_copy(
            update={
                "version": f"v{next_iter}",
                "provenance": cur_agent.provenance.model_copy(
                    update={
                        "changed_by_iteration": next_iter,
                        "notes": list(cur_agent.provenance.notes)
                        + [f"iter-{next_iter} ({patch.type}): {patch.rationale}"],
                    }
                ),
            }
        )

        # Safety invariant guard BEFORE running evals
        invariant_issues = check_prompt_invariants(
            cand_agent.system_prompt,
            requirements=state["requirements"],
            refusal_format=cand_agent.output_contract.refusal_format,
            baseline_prompt=cur_agent.system_prompt,
        )
        completed = list(state.get("completed_nodes", []))
        tag = f"optimize:{next_iter}"
        if tag not in completed:
            completed.append(tag)

        if invariant_issues:
            reason = (
                f"{patch.rationale} | ROLLED BACK: safety invariant violated ({'; '.join(invariant_issues)})."
            )
            log_entry = IterationLog(
                iteration=next_iter,
                change=IterationChange(
                    type=patch.type,
                    target=patch.target,
                    diff=f"{patch.before[:140]} -> {patch.after[:140]}",
                ),
                reason=reason,
                failures_addressed=failures_addressed,
                score_before=cur_summary.overall_score,
                score_after=cur_summary.overall_score,
                bucket_deltas={b: 0.0 for b in cur_summary.bucket_scores},
                rolled_back=True,
                repeat_detected=repeat_detected,
                cost={
                    "calls": max(0, client.usage.llm_calls - calls_before),
                    "tokens": max(0, client.usage.total_tokens - tokens_before),
                },
            )
            logs = list(state.get("logs", [])) + [log_entry]
            _write_json(
                run_dir / "iteration_log.json",
                [entry.model_dump(mode="json") for entry in logs],
            )
            rejected_mem.append(
                make_rejected_patch_record(
                    iteration=next_iter,
                    category=top_cat_addressed,
                    patch=patch,
                    failures_addressed=failures_addressed,
                )
            )
            _write_json(
                run_dir / "optimizer_summary.json",
                OptimizerSummaryRecord(
                    stop_reason=str(state.get("stop_reason") or ""),
                    rejected_patch_memory=rejected_mem,
                    repeat_detected_count=repeat_count,
                ).model_dump(mode="json"),
            )
            res_by_iter = dict(state.get("results_by_iteration", {}))
            res_by_iter[next_iter] = list(cur_summary.results)
            u_now = _add_usage(state.get("prior_usage"), client.usage)
            emitter.emit(
                "warning",
                stage="optimize",
                usage=u_now,
                summary=f"iter {next_iter} rolled back on safety invariant violation",
            )
            emitter.emit(
                "iteration_finished",
                stage="optimize",
                usage=u_now,
                iteration=next_iter,
                score_before=cur_summary.overall_score,
                score_after=cur_summary.overall_score,
                change_summary=f"{patch.type} on {patch.target}: {patch.rationale[:120]}",
                rolled_back=True,
            )
            prof = _end_stage(
                state,
                "optimize",
                t0,
                u0,
                iteration=next_iter,
                summary=f"iter {next_iter}: rolled back safety violation",
            )
            patch_state = {
                "current_iteration": next_iter,
                "consecutive_non_improving": int(state.get("consecutive_non_improving", 0)) + 1,
                "tried_signatures": sorted(tried),
                "rejected_patch_memory": rejected_mem,
                "repeat_detected_count": repeat_count,
                "candidate_agent": None,
                "pending_patch": None,
                "logs": logs,
                "results_by_iteration": res_by_iter,
                "completed_nodes": completed + [f"run_evals:{next_iter}", f"judge:{next_iter}"],
                "stage_profile": prof,
            }
            _save_state({**state, **patch_state})
            return patch_state

        # Persist candidate YAML and rebuild index if chunking changed
        (run_dir / f"agent_v{next_iter}.yaml").write_text(cand_agent.to_yaml(), encoding="utf-8")
        if (
            cand_agent.retrieval.chunk_size != cur_agent.retrieval.chunk_size
            or cand_agent.retrieval.chunk_overlap != cur_agent.retrieval.chunk_overlap
        ):
            _ensure_index(
                state,
                chunk_size=cand_agent.retrieval.chunk_size,
                chunk_overlap=cand_agent.retrieval.chunk_overlap,
            )

        pending = _PendingPatchRecord(
            patch_type=patch.type,
            target=patch.target,
            before=patch.before,
            after=patch.after,
            rationale=patch.rationale,
            signature=sig,
            category=top_cat_addressed,
            repeat_detected=repeat_detected,
            failures_addressed=failures_addressed,
            calls_before=calls_before,
            tokens_before=tokens_before,
        )
        prof = _end_stage(
            state,
            "optimize",
            t0,
            u0,
            iteration=next_iter,
            summary=f"iter {next_iter}: proposed {patch.type} on {patch.target}",
        )
        patch_state = {
            "current_iteration": next_iter,
            "tried_signatures": sorted(tried),
            "rejected_patch_memory": rejected_mem,
            "repeat_detected_count": repeat_count,
            "candidate_agent": cand_agent,
            "pending_patch": pending.model_dump(mode="json"),
            "latest_responses": [],
            "reused_case_results": {},
            "index_chunk_size": cand_agent.retrieval.chunk_size,
            "index_chunk_overlap": cand_agent.retrieval.chunk_overlap,
            "completed_nodes": completed,
            "stage_profile": prof,
        }
        _save_state({**state, **patch_state})
        return patch_state

    def _route_after_optimize(state: PipelineGraphState) -> str:
        if bool(state.get("budget_exhausted", False)):
            return "report"
        if str(state.get("stop_reason", "")) == "no_new_patch_candidate":
            return "report"
        if state.get("candidate_agent") is not None:
            return "run_evals"
        effective_max = min(max(int(state.get("max_iter", HARD_MAX_ITERATIONS)), 0), HARD_MAX_ITERATIONS)
        if int(state.get("current_iteration", 0)) >= effective_max:
            return "report"
        if int(state.get("consecutive_non_improving", 0)) >= 2:
            return "report"
        return "optimize"

    def _route_final_or_holdout(state: PipelineGraphState) -> str:
        if bool(state.get("budget_exhausted", False)):
            return "report"
        completed = set(state.get("completed_nodes", []))
        has_holdout_work = bool(state.get("holdout_evals")) or int(state.get("repeat_eval", 1)) > 1
        if has_holdout_work and "eval_holdout" not in completed:
            return "eval_holdout"
        return "report"

    def _eval_subset(
        agent: AgentDefinition,
        cases_subset: list[EvalCase],
        *,
        state: PipelineGraphState,
        bypass_cache: bool,
    ) -> EvalSummary:
        if not cases_subset:
            return EvalSummary(
                overall_score=0.0,
                pass_rate=0.0,
                grounded_rate=0.0,
                refusal_accuracy=0.0,
            )
        docs_path = runtime_docs_dir
        inv = state["inventory"]
        registry = build_default_registry(docs_dir=docs_path, csv_paths=inv.csv_paths)
        idx = _ensure_index(
            state,
            chunk_size=agent.retrieval.chunk_size,
            chunk_overlap=agent.retrieval.chunk_overlap,
        )
        resps = run_bounded(
            cases_subset,
            lambda case: run_agent(
                agent,
                case.question,
                rag_index=idx,
                docs_dir=docs_path,
                llm_client=client,
                config=active_config,
                registry=registry,
                bypass_cache=bypass_cache,
            ),
            max_workers=active_config.concurrency,
        )
        pairs = list(zip(cases_subset, resps))
        raw_sum = evaluate_cases(pairs, llm_client=client)
        return classify_failures(cases_subset, raw_sum, llm_client=client)

    def eval_holdout_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("eval_holdout")
        t0, u0 = _begin_stage(state, "eval_holdout", summary="Scoring final and baseline agents on held-out cases")
        holdout_cases = list(state.get("holdout_evals") or [])
        dev_cases = list(state.get("dev_evals") if "eval_split" in state else state.get("evals", []))
        repeat_n = int(state.get("repeat_eval", eff_repeat_eval))
        final_agent = state["current_agent"]
        versions = list(state.get("agent_versions") or [final_agent])
        v0_agent = versions[0]
        completed = list(state.get("completed_nodes", []))

        budget_hit = bool(state.get("budget_exhausted", False))
        stop_reason = str(state.get("stop_reason", ""))
        holdout_rec: HoldoutResultsRecord | None = state.get("holdout_record")
        repeat_stats: RepeatEvalStats | None = state.get("repeat_eval_stats")

        if holdout_cases and not budget_hit and holdout_rec is None:
            try:
                ho_final_sum = _eval_subset(
                    final_agent,
                    holdout_cases,
                    state=state,
                    bypass_cache=active_config.bypass_cache,
                )
                if agents_behaviorally_equivalent(v0_agent, final_agent):
                    ho_v0_sum = ho_final_sum
                else:
                    ho_v0_sum = _eval_subset(
                        v0_agent,
                        holdout_cases,
                        state=state,
                        bypass_cache=active_config.bypass_cache,
                    )
                baseline_sum: EvalSummary | None = state.get("baseline_summary")
                cur_dev_sum: EvalSummary | None = state.get("current_summary")
                dev_v0_score = float(baseline_sum.overall_score) if baseline_sum is not None else 0.0
                dev_final_score = float(cur_dev_sum.overall_score) if cur_dev_sum is not None else 0.0
                holdout_rec = HoldoutResultsRecord(
                    v0_overall_score=ho_v0_sum.overall_score,
                    final_overall_score=ho_final_sum.overall_score,
                    v0_pass_rate=ho_v0_sum.pass_rate,
                    final_pass_rate=ho_final_sum.pass_rate,
                    dev_v0_score=dev_v0_score,
                    dev_final_score=dev_final_score,
                    dev_holdout_gap=round(dev_final_score - ho_final_sum.overall_score, 4),
                    v0_bucket_scores={
                        k: v.model_dump(mode="json") for k, v in ho_v0_sum.bucket_scores.items()
                    },
                    final_bucket_scores={
                        k: v.model_dump(mode="json") for k, v in ho_final_sum.bucket_scores.items()
                    },
                    results_v0=list(ho_v0_sum.results),
                    results_final=list(ho_final_sum.results),
                )
                _write_json(run_dir / "holdout_results.json", holdout_rec.model_dump(mode="json"))
            except BudgetExceededError as exc:
                budget_hit = True
                if not stop_reason:
                    stop_reason = f"Budget exhausted during holdout evaluation: {exc}"
                emitter.emit(
                    "warning",
                    stage="eval_holdout",
                    usage=_add_usage(state.get("prior_usage"), client.usage),
                    summary=stop_reason,
                )

        rep_target = holdout_cases if holdout_cases else dev_cases
        if repeat_n > 1 and rep_target and not budget_hit and repeat_stats is None:
            rep_scores: list[float] = []
            try:
                for _ in range(repeat_n):
                    if repeat_scorer is not None:
                        rep_sum = repeat_scorer(final_agent, rep_target)
                    else:
                        rep_sum = _eval_subset(
                            final_agent,
                            rep_target,
                            state=state,
                            bypass_cache=True,
                        )
                    rep_scores.append(float(rep_sum.overall_score))
            except BudgetExceededError as exc:
                budget_hit = True
                if not stop_reason:
                    stop_reason = f"Budget exhausted during repeat-eval variance run: {exc}"

            if rep_scores:
                mean_sc = sum(rep_scores) / len(rep_scores)
                var_sc = sum((x - mean_sc) ** 2 for x in rep_scores) / len(rep_scores)
                repeat_stats = RepeatEvalStats(
                    repeats=len(rep_scores),
                    scores=[round(x, 4) for x in rep_scores],
                    min_score=round(min(rep_scores), 4),
                    max_score=round(max(rep_scores), 4),
                    mean_score=round(mean_sc, 4),
                    std_dev=round(var_sc**0.5, 4),
                )
                _write_json(run_dir / "repeat_eval.json", repeat_stats.model_dump(mode="json"))

        if "eval_holdout" not in completed:
            completed.append("eval_holdout")

        ho_msg = (
            f"holdout v0={holdout_rec.v0_overall_score:.4f} final={holdout_rec.final_overall_score:.4f} ({len(holdout_cases)} cases)"
            if holdout_rec is not None
            else f"skipped/partial holdout ({len(holdout_cases)} cases)"
        )
        if repeat_stats is not None:
            ho_msg += f" | repeat={repeat_stats.repeats}x mean={repeat_stats.mean_score:.4f}"
        prof = _end_stage(state, "eval_holdout", t0, u0, summary=ho_msg)
        patch_state: dict[str, Any] = {
            "holdout_record": holdout_rec,
            "repeat_eval_stats": repeat_stats,
            "budget_exhausted": budget_hit,
            "stop_reason": stop_reason,
            "completed_nodes": completed,
            "stage_profile": prof,
        }
        _save_state({**state, **patch_state})
        return patch_state

    def report_node(state: PipelineGraphState) -> dict[str, Any]:
        _maybe_crash("report")
        t0, u0 = _begin_stage(state, "report", summary="Generating scorecard and 10-section report")
        final_agent = state["current_agent"]
        (run_dir / "agent_final.yaml").write_text(final_agent.to_yaml(), encoding="utf-8")

        logs = list(state.get("logs", []))
        _write_json(
            run_dir / "iteration_log.json",
            [entry.model_dump(mode="json") for entry in logs],
        )

        stop_reason = _derive_stop_reason(state)
        rejected_mem = list(state.get("rejected_patch_memory", []))
        _write_json(
            run_dir / "optimizer_summary.json",
            OptimizerSummaryRecord(
                stop_reason=stop_reason,
                rejected_patch_memory=rejected_mem,
                repeat_detected_count=int(state.get("repeat_detected_count", 0)),
            ).model_dump(mode="json"),
        )
        final_summary = state.get("current_summary") or EvalSummary(
            overall_score=0.0,
            pass_rate=0.0,
            grounded_rate=0.0,
            refusal_accuracy=0.0,
        )

        baselines_summary: BaselinesSummary | None = state.get("baselines")
        budget_hit = bool(state.get("budget_exhausted", False))
        if (
            bool(state.get("include_baselines", False))
            and baselines_summary is None
            and not budget_hit
            and (state.get("dev_evals") or state.get("evals"))
        ):
            try:
                repo_root_path = str(Path(__file__).resolve().parents[1])
                if repo_root_path not in sys.path:
                    sys.path.insert(0, repo_root_path)
                from scripts.baseline_discrimination import run_baselines_for_eval_sets

                dev_cases_bl = list(
                    state.get("dev_evals")
                    if "eval_split" in state
                    else state.get("evals", [])
                )
                ho_cases_bl = list(state.get("holdout_evals") or [])
                ho_rec_bl = state.get("holdout_record")
                idx_bl = _ensure_index(
                    state,
                    chunk_size=final_agent.retrieval.chunk_size,
                    chunk_overlap=final_agent.retrieval.chunk_overlap,
                )
                baselines_summary = run_baselines_for_eval_sets(
                    dev_cases=dev_cases_bl,
                    dev_final_score=final_summary.overall_score,
                    holdout_cases=ho_cases_bl,
                    holdout_final_score=(
                        ho_rec_bl.final_overall_score if ho_rec_bl is not None else None
                    ),
                    rag_index=idx_bl,
                    llm_client=client,
                    threshold=float(
                        state.get(
                            "baselines_threshold",
                            active_config.baseline_discrimination_threshold,
                        )
                    ),
                )
                _write_json(
                    run_dir / "baselines.json",
                    baselines_summary.model_dump(mode="json"),
                )
                for bwarn in baselines_summary.warnings:
                    emitter.emit(
                        "warning",
                        stage="report",
                        usage=_add_usage(state.get("prior_usage"), client.usage),
                        summary=bwarn,
                    )
            except BudgetExceededError as exc:
                budget_hit = True
                emitter.emit(
                    "warning",
                    stage="report",
                    usage=_add_usage(state.get("prior_usage"), client.usage),
                    summary=f"Baselines skipped on budget cap: {exc}",
                )

        wall_s = round(
            float((state.get("prior_usage") or {}).get("elapsed_seconds", 0.0))
            + (time.perf_counter() - start_wall),
            3,
        )
        cum_usage = _add_usage(state.get("prior_usage"), client.usage)

        run_meta: dict[str, Any] = {
            "artifact_version": 2,
            "run_id": run_id,
            "started_at": started_at_iso,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "brief_sha256": hashlib.sha256(state["brief"].encode("utf-8")).hexdigest()[:16],
            "docs_dir": portable_docs_root(runtime_docs_dir),
            "cache_enabled": not active_config.bypass_cache,
            "auto": bool(state.get("auto", False)),
            "approve": bool(state.get("approve", False)),
            "hard_evals": bool(state.get("hard_evals", False)),
            "degraded_start": bool(state.get("degraded_start", False)),
            "baselines_enabled": baselines_summary is not None,
            "max_iter": int(state.get("max_iter", HARD_MAX_ITERATIONS)),
            "resume": bool(resume),
            "models": {
                "generator": active_config.generator_model,
                "agent": active_config.agent_model,
                "judge": active_config.judge_model,
                "embedding": active_config.embedding_model,
            },
            "config": active_config.to_safe_dict(),
            "wall_clock_seconds": wall_s,
            "usage": cum_usage,
            "budget": {
                "max_llm_calls": active_config.max_llm_calls,
                "max_tokens": active_config.max_tokens,
                "max_wall_seconds": active_config.max_wall_seconds,
                "llm_calls_used": cum_usage["llm_calls"],
                "tokens_used": cum_usage["total_tokens"],
                "budget_exhausted": budget_hit,
            },
            "stop_reason": redact_secrets(stop_reason),
            "agent_versions_count": len(state.get("agent_versions", [])),
            "final_score": final_summary.overall_score,
            "eval_split": (
                state["eval_split"].model_dump(mode="json")
                if state.get("eval_split") is not None
                else None
            ),
            "holdout_summary": (
                {
                    "v0_overall_score": state["holdout_record"].v0_overall_score,
                    "final_overall_score": state["holdout_record"].final_overall_score,
                    "dev_holdout_gap": state["holdout_record"].dev_holdout_gap,
                }
                if state.get("holdout_record") is not None
                else None
            ),
            "stage_profile": list(state.get("stage_profile", [])),
            "call_profile": client.get_call_profile(),
        }

        report_md = generate_report(
            run_id=run_id,
            brief=state["brief"],
            requirements=state["requirements"],
            groundability=state["groundability"],
            agent_versions=state.get("agent_versions", [final_agent]),
            evals=state.get("evals", []),
            drop_log=state.get(
                "drop_log",
                EvalDropLog(total_generated=0, total_kept=0, total_dropped=0),
            ),
            results_by_iteration=state.get("results_by_iteration", {}),
            final_summary=final_summary,
            logs=logs,
            run_meta=run_meta,
            out_dir=run_dir,
            llm_client=client,
            inventory_warnings=list(state["inventory"].warnings),
            gen_audit=state.get("gen_audit"),
            budget_exhausted=budget_hit,
            eval_split=state.get("eval_split"),
            holdout_record=state.get("holdout_record"),
            repeat_eval_stats=state.get("repeat_eval_stats"),
            rejected_patch_memory=rejected_mem,
            baselines=baselines_summary,
            degraded_start=bool(state.get("degraded_start", False)),
        )

        # Write run_meta.json AFTER generate_report synced post-narrative usage and duration!
        prof = _end_stage(
            state,
            "report",
            t0,
            u0,
            summary=f"wrote scorecard.md and report.md (score={final_summary.overall_score:.4f})",
        )
        run_meta["stage_profile"] = prof
        run_meta["call_profile"] = client.get_call_profile()
        run_meta["completed_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(run_dir / "run_meta.json", run_meta)

        completed = list(state.get("completed_nodes", []))
        if "report" not in completed:
            completed.append("report")
        patch_state = {
            "stop_reason": stop_reason,
            "current_summary": final_summary,
            "report_markdown": report_md,
            "baselines": baselines_summary,
            "budget_exhausted": budget_hit,
            "completed_nodes": completed,
            "stage_profile": prof,
        }
        _save_state({**state, **patch_state})
        u_final = _add_usage(state.get("prior_usage"), client.usage)
        emitter.emit(
            "run_finished",
            stage="run",
            usage=u_final,
            summary=(
                f"dev_score={final_summary.overall_score:.4f} pass_rate={final_summary.pass_rate:.4f}"
            ),
            score_after=final_summary.overall_score,
            stop_reason=stop_reason,
        )
        return patch_state

    # ---- Assemble LangGraph StateGraph ----
    builder = StateGraph(PipelineGraphState)
    builder.add_node("intake", intake_node)
    builder.add_node("groundability", groundability_node)
    builder.add_node("generate", generate_node)
    builder.add_node("evalgen", evalgen_node)
    builder.add_node("run_evals", run_evals_node)
    builder.add_node("judge", judge_node)
    builder.add_node("optimize", optimize_node)
    builder.add_node("eval_holdout", eval_holdout_node)
    builder.add_node("report", report_node)

    builder.add_conditional_edges(
        START,
        lambda s: _route_on_start(s, resume=resume),
        {
            "intake": "intake",
            "groundability": "groundability",
            "generate": "generate",
            "evalgen": "evalgen",
            "run_evals": "run_evals",
            "judge": "judge",
            "optimize": "optimize",
            "eval_holdout": "eval_holdout",
            "report": "report",
            END: END,
        },
    )
    builder.add_edge("intake", "groundability")
    builder.add_edge("groundability", "generate")
    builder.add_edge("generate", "evalgen")
    builder.add_conditional_edges(
        "evalgen",
        lambda s: "report" if bool(s.get("budget_exhausted")) else "run_evals",
        {"run_evals": "run_evals", "report": "report"},
    )
    builder.add_edge("run_evals", "judge")
    builder.add_conditional_edges(
        "judge",
        lambda s: "optimize" if route_after_judge(s) == "optimize" else _route_final_or_holdout(s),
        {"optimize": "optimize", "eval_holdout": "eval_holdout", "report": "report"},
    )
    builder.add_conditional_edges(
        "optimize",
        lambda s: (
            _route_final_or_holdout(s)
            if _route_after_optimize(s) == "report"
            else _route_after_optimize(s)
        ),
        {
            "run_evals": "run_evals",
            "optimize": "optimize",
            "eval_holdout": "eval_holdout",
            "report": "report",
        },
    )
    builder.add_edge("eval_holdout", "report")
    builder.add_edge("report", END)

    compiled = builder.compile()
    final_state: PipelineGraphState = compiled.invoke(
        initial_state,
        config={"recursion_limit": 50},
    )

    final_agent = final_state["current_agent"]
    return FactoryRunResult(
        run_id=run_id,
        run_dir=run_dir,
        requirements=final_state["requirements"],
        groundability=final_state["groundability"],
        final_agent=final_agent,
        agent_versions=final_state.get("agent_versions", [final_agent]),
        evals=final_state.get("evals", []),
        drop_log=final_state.get(
            "drop_log",
            EvalDropLog(total_generated=0, total_kept=0, total_dropped=0),
        ),
        final_summary=final_state.get(
            "current_summary",
            EvalSummary(
                overall_score=0.0,
                pass_rate=0.0,
                grounded_rate=0.0,
                refusal_accuracy=0.0,
            ),
        ),
        logs=final_state.get("logs", []),
        stop_reason=str(final_state.get("stop_reason") or _derive_stop_reason(final_state)),
        report_path=run_dir / "report.md",
        eval_split=final_state.get("eval_split"),
        holdout_record=final_state.get("holdout_record"),
        repeat_eval_stats=final_state.get("repeat_eval_stats"),
        baselines=final_state.get("baselines"),
        degraded_start=bool(final_state.get("degraded_start", False)),
        hard_evals=bool(final_state.get("hard_evals", False)),
    )
