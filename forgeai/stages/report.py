"""Phase 8 reporting: machine-readable scorecard and comprehensive 10-section report."""

from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path
from typing import Any

from forgeai.llm import BudgetExceededError, LLMCallError, LLMClient, load_prompt, redact_secrets
from forgeai.schemas import (
    AgentDefinition,
    BaselinesSummary,
    BaselineSplitReport,
    CaseResult,
    EvalCase,
    EvalSplitInfo,
    HoldoutResultsRecord,
    IterationLog,
    RepeatEvalStats,
    Requirements,
)
from forgeai.stages.evalgen import EvalDropLog
from forgeai.stages.groundability import GroundabilityReport
from forgeai.stages.judge import BUCKET_WEIGHTS, EvalSummary, case_score

logger = logging.getLogger(__name__)


def _is_passing(result: CaseResult) -> bool:
    return (
        result.failure_category is None
        and result.scores.grounded
        and result.scores.correct
        and result.scores.refusal_ok
    )


def _compute_iteration_row(
    iteration: int,
    results: list[CaseResult],
    case_map: dict[str, EvalCase],
) -> dict[str, Any]:
    if not results:
        return {
            "iteration": iteration,
            "count": 0,
            "overall_score": 0.0,
            "pass_rate": 0.0,
            "grounded_rate": 0.0,
            "refusal_accuracy": 0.0,
        }

    bucket_scores: dict[str, list[float]] = {}
    passed = 0
    grounded = 0
    refusal_ok = 0
    for res in results:
        case = case_map.get(res.case_id)
        if _is_passing(res):
            passed += 1
        if res.scores.grounded:
            grounded += 1
        if res.scores.refusal_ok:
            refusal_ok += 1
        if case is not None:
            sc = case_score(case, res)
            bucket_scores.setdefault(case.category, []).append(sc)

    total_w = sum(BUCKET_WEIGHTS[b] for b in bucket_scores if bucket_scores[b] and b in BUCKET_WEIGHTS)
    if total_w > 0:
        overall = sum(
            (BUCKET_WEIGHTS[b] / total_w) * (sum(vals) / len(vals))
            for b, vals in bucket_scores.items()
            if vals and b in BUCKET_WEIGHTS
        )
    else:
        overall = passed / len(results)

    n = len(results)
    return {
        "iteration": iteration,
        "count": n,
        "overall_score": round(overall, 4),
        "pass_rate": round(passed / n, 4),
        "grounded_rate": round(grounded / n, 4),
        "refusal_accuracy": round(refusal_ok / n, 4),
    }


def render_scorecard_markdown(
    *,
    results_by_iteration: dict[int, list[CaseResult]],
    evals: list[EvalCase],
    final_summary: EvalSummary,
    include_title: bool = True,
    eval_split: EvalSplitInfo | None = None,
    holdout_record: HoldoutResultsRecord | None = None,
    repeat_eval_stats: RepeatEvalStats | None = None,
) -> str:
    """Render per-iteration and per-bucket metrics tables as Markdown."""
    case_map = {c.id: c for c in evals}
    lines: list[str] = []
    if include_title:
        lines.extend(["# ForgeAI Evaluation Scorecard", ""])
    lines.extend(
        [
            "### Final Summary Metrics (Dev Set)",
            "",
            f"- **Overall Weighted Score**: `{final_summary.overall_score:.4f}`",
            f"- **Pass Rate**: `{final_summary.pass_rate:.4f}`",
            f"- **Grounded Rate**: `{final_summary.grounded_rate:.4f}`",
            f"- **Refusal Accuracy**: `{final_summary.refusal_accuracy:.4f}`",
            f"- **Deterministic Judge Share**: `{final_summary.deterministic_share:.4f}`",
            f"- **Judged By Counts**: `{final_summary.judged_by_counts}`",
        ]
    )
    if eval_split is not None:
        lines.append(
            f"- **Eval Split**: `dev={len(eval_split.dev_ids)}`, `holdout={len(eval_split.holdout_ids)}` "
            f"(seed={eval_split.seed}, holdout_frac={eval_split.holdout_frac:.2f}, "
            f"no_holdout={eval_split.no_holdout}, tiny_fallback={eval_split.tiny_fallback})"
        )
    lines.extend(
        [
            "",
            "### Per-Iteration Progression (Dev Set)",
            "",
            "| Iteration | Cases Evaluated | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )

    if results_by_iteration:
        for it in sorted(results_by_iteration):
            row = _compute_iteration_row(it, results_by_iteration[it], case_map)
            lines.append(
                f"| {row['iteration']} | {row['count']} | {row['overall_score']:.4f} | "
                f"{row['pass_rate']:.4f} | {row['grounded_rate']:.4f} | {row['refusal_accuracy']:.4f} |"
            )
    else:
        lines.append("| 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |")

    lines.extend(
        [
            "",
            "### Final Per-Bucket Breakdown (Dev Set)",
            "",
            "| Bucket | Weight | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    active_w = sum(
        BUCKET_WEIGHTS.get(b, 0.0)
        for b, st in final_summary.bucket_scores.items()
        if st.count > 0
    )
    for bucket_name, st in final_summary.bucket_scores.items():
        norm_w = (BUCKET_WEIGHTS.get(bucket_name, 0.0) / active_w) if active_w > 0 else 0.0
        lines.append(
            f"| `{bucket_name}` | {norm_w:.2f} | {st.count} | {st.passed} | "
            f"{st.pass_rate:.4f} | {st.mean_score:.4f} | {st.grounded_rate:.4f} | {st.refusal_rate:.4f} |"
        )
    if not final_summary.bucket_scores:
        lines.append("| *(none)* | 0.00 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |")

    dev_subtypes: dict[str, list[tuple[EvalCase, CaseResult]]] = {}
    for res in final_summary.results:
        c = case_map.get(res.case_id)
        if c is None:
            continue
        sub = str(c.subtype or "general").strip() or "general"
        dev_subtypes.setdefault(sub, []).append((c, res))
    if "hard" in dev_subtypes or len(dev_subtypes) > 1:
        lines.extend(
            [
                "",
                "### Subtype Breakdown (Dev Set)",
                "",
                "| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for sub_name in sorted(dev_subtypes):
            items = dev_subtypes[sub_name]
            n_sub = len(items)
            p_sub = sum(1 for _c, r in items if _is_passing(r))
            m_sub = sum(case_score(c, r) for c, r in items) / n_sub if n_sub else 0.0
            g_sub = sum(1 for _c, r in items if r.scores.grounded) / n_sub if n_sub else 0.0
            lines.append(
                f"| `{sub_name}` | {n_sub} | {p_sub} | {p_sub / n_sub:.4f} | "
                f"{m_sub:.4f} | {g_sub:.4f} |"
            )

    if eval_split is not None and (eval_split.warnings or eval_split.no_holdout):
        lines.extend(["", "### Held-Out Evaluation Warning", ""])
        if eval_split.warnings:
            for warn in eval_split.warnings:
                lines.append(f"- {redact_secrets(warn)}")
        else:
            lines.append("- Held-out split was disabled (--no-holdout); all cases were used in dev.")

    if holdout_record is not None:
        dev_v0 = holdout_record.dev_v0_score
        dev_fin = holdout_record.dev_final_score
        ho_v0 = holdout_record.v0_overall_score
        ho_fin = holdout_record.final_overall_score
        gap = holdout_record.dev_holdout_gap
        ho_n = len(holdout_record.results_final)
        if gap > 0.05:
            gap_note = (
                f"Dev improved `{dev_v0:.4f} -> {dev_fin:.4f}` while holdout moved "
                f"`{ho_v0:.4f} -> {ho_fin:.4f}` (dev-holdout gap `{gap:+.4f}`); "
                "part of the dev gain may be eval-set fitting."
            )
        elif gap < -0.05:
            gap_note = (
                f"Dev moved `{dev_v0:.4f} -> {dev_fin:.4f}` while holdout moved "
                f"`{ho_v0:.4f} -> {ho_fin:.4f}` (dev-holdout gap `{gap:+.4f}`); "
                f"holdout scored higher than dev across the {ho_n} held-out case(s), likely due to small holdout sample size."
            )
        else:
            gap_note = (
                f"Dev moved `{dev_v0:.4f} -> {dev_fin:.4f}` while holdout moved "
                f"`{ho_v0:.4f} -> {ho_fin:.4f}` (dev-holdout gap `{gap:+.4f}`), "
                f"indicating consistent metrics across dev and the {ho_n} held-out case(s)."
            )

        lines.extend(
            [
                "",
                "### Dev vs Holdout Generalization",
                "",
                "| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |",
                "|---|---:|---:|---:|---:|",
                f"| Baseline (`v0`) | {dev_v0:.4f} | {ho_v0:.4f} | {holdout_record.v0_pass_rate:.4f} | {dev_v0 - ho_v0:+.4f} |",
                f"| Final | {dev_fin:.4f} | {ho_fin:.4f} | {holdout_record.final_pass_rate:.4f} | {gap:+.4f} |",
                "",
                f"- **Interpretation**: {gap_note}",
            ]
        )
        if holdout_record.final_bucket_scores:
            lines.extend(
                [
                    "",
                    "| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for bname, binfo in holdout_record.final_bucket_scores.items():
                if isinstance(binfo, dict):
                    lines.append(
                        f"| `{bname}` | {int(binfo.get('count', 0))} | {int(binfo.get('passed', 0))} | "
                        f"{float(binfo.get('pass_rate', 0.0)):.4f} | {float(binfo.get('mean_score', 0.0)):.4f} | "
                        f"{float(binfo.get('grounded_rate', 0.0)):.4f} | {float(binfo.get('refusal_rate', 0.0)):.4f} |"
                    )
        ho_subtypes: dict[str, list[tuple[EvalCase, CaseResult]]] = {}
        for res in holdout_record.results_final:
            c = case_map.get(res.case_id)
            if c is None:
                continue
            sub = str(c.subtype or "general").strip() or "general"
            ho_subtypes.setdefault(sub, []).append((c, res))
        if "hard" in ho_subtypes:
            lines.extend(
                [
                    "",
                    "### Holdout Subtype Breakdown",
                    "",
                    "| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for sub_name in sorted(ho_subtypes):
                items = ho_subtypes[sub_name]
                n_sub = len(items)
                p_sub = sum(1 for _c, r in items if _is_passing(r))
                m_sub = sum(case_score(c, r) for c, r in items) / n_sub if n_sub else 0.0
                g_sub = sum(1 for _c, r in items if r.scores.grounded) / n_sub if n_sub else 0.0
                lines.append(
                    f"| `{sub_name}` | {n_sub} | {p_sub} | {p_sub / n_sub:.4f} | "
                    f"{m_sub:.4f} | {g_sub:.4f} |"
                )

    if repeat_eval_stats is not None and repeat_eval_stats.repeats > 1:
        lines.extend(
            [
                "",
                "### Run-to-Run Score Variance (--repeat-eval)",
                "",
                f"- **Repeats (cache bypassed)**: `{repeat_eval_stats.repeats}`",
                f"- **Summary**: `min={repeat_eval_stats.min_score:.4f}`, "
                f"`max={repeat_eval_stats.max_score:.4f}`, "
                f"`mean={repeat_eval_stats.mean_score:.4f}`, "
                f"`std_dev={repeat_eval_stats.std_dev:.4f}`",
                f"- **Scores**: `{[round(float(s), 4) for s in repeat_eval_stats.scores]}`",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _format_bullets(items: list[str], empty_text: str = "None.") -> list[str]:
    if not items:
        return [f"- {empty_text}"]
    return [f"- {redact_secrets(str(item))}" for item in items]


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[idx]


def _truncate_clean(text: str, limit: int = 140) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    clipped = cleaned[: max(1, limit - 3)].rsplit(" ", 1)[0].rstrip(",;:-")
    if not clipped:
        clipped = cleaned[: max(1, limit - 3)]
    return f"{clipped}..."


def generate_report(
    *,
    run_id: str,
    brief: str,
    requirements: Requirements,
    groundability: GroundabilityReport,
    agent_versions: list[AgentDefinition],
    evals: list[EvalCase],
    drop_log: EvalDropLog,
    results_by_iteration: dict[int, list[CaseResult]],
    final_summary: EvalSummary,
    logs: list[IterationLog],
    run_meta: dict[str, Any],
    out_dir: Path | str,
    llm_client: LLMClient | None = None,
    inventory_warnings: list[str] | None = None,
    gen_audit: dict[str, Any] | None = None,
    budget_exhausted: bool = False,
    eval_split: EvalSplitInfo | None = None,
    holdout_record: HoldoutResultsRecord | None = None,
    repeat_eval_stats: RepeatEvalStats | None = None,
    rejected_patch_memory: list[Any] | None = None,
    baselines: BaselinesSummary | None = None,
    degraded_start: bool = False,
) -> str:
    """Write `scorecard.md` and full 10-section `report.md` (plus discrimination Section 11 when baselines run)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    scorecard_md = render_scorecard_markdown(
        results_by_iteration=results_by_iteration,
        evals=evals,
        final_summary=final_summary,
        include_title=True,
        eval_split=eval_split,
        holdout_record=holdout_record,
        repeat_eval_stats=repeat_eval_stats,
    )
    (target_dir / "scorecard.md").write_text(scorecard_md, encoding="utf-8")
    scorecard_embedded = render_scorecard_markdown(
        results_by_iteration=results_by_iteration,
        evals=evals,
        final_summary=final_summary,
        include_title=False,
        eval_split=eval_split,
        holdout_record=holdout_record,
        repeat_eval_stats=repeat_eval_stats,
    )

    final_agent = agent_versions[-1] if agent_versions else None
    case_map = {c.id: c for c in evals}
    final_results = list(final_summary.results)
    if not final_results and results_by_iteration:
        final_results = list(results_by_iteration[max(results_by_iteration)])

    failing_results = [r for r in final_results if not _is_passing(r)]
    stop_reason = str(run_meta.get("stop_reason", "Completed."))
    warnings = list(inventory_warnings or [])

    # Build mandatory caveats upfront so both narrative prompt and Section 10 stay aligned.
    caveats: list[str] = [
        "Synthetic evaluation disclaimer: evaluation cases were automatically generated from "
        "indexed source text rather than real production user traffic, so high scores do not "
        "guarantee performance on unseen phrasings, adversarial prompts, or updated corpora.",
    ]
    if final_summary.overall_score >= 0.9999 and not failing_results:
        caveats.append(
            "100% synthetic pass caveat: achieving a 1.0000 score on this generated eval set "
            "reflects conformance within the audited sample size and current documents only; "
            "monitor real queries for drift, unindexed file additions, and edge phrasing."
        )
    if budget_exhausted or "budget" in stop_reason.lower():
        caveats.append(
            f"Run budget caveat: execution stopped early due to configured budget limits ({stop_reason}). "
            "Remaining optimization iterations or partial evaluation cases may be incomplete."
        )
    expected_dev_count = len(eval_split.dev_ids) if eval_split is not None else len(evals)
    if len(final_results) < expected_dev_count:
        caveats.append(
            f"Partial evaluation caveat: only {len(final_results)} of {expected_dev_count} dev eval "
            "cases were completed in the final iteration."
        )
    if groundability.ungrounded_count > 0:
        caveats.append(
            f"Corpus gap caveat: {groundability.ungrounded_count} brief topic(s) lacked corpus "
            "support during groundability verification and were moved to explicit `must_refuse` rules."
        )
    if warnings:
        caveats.append(
            f"Document ingestion caveat: {len(warnings)} file/corpus warning(s) were emitted "
            "(such as empty, duplicate, corrupt, or non-extractable files)."
        )
    if drop_log.warnings:
        caveats.append(
            f"Eval generation shortfall caveat: {len(drop_log.warnings)} warning(s) recorded "
            "during stratified generation/dedup validation."
        )
    rolled_back_count = sum(1 for entry in logs if entry.rolled_back)
    if rolled_back_count:
        caveats.append(
            f"Optimizer rollback caveat: {rolled_back_count} candidate patch(es) were rolled back "
            "after violating safety invariants or causing score regressions."
        )
    if eval_split is not None and eval_split.warnings:
        caveats.extend(eval_split.warnings)
    elif eval_split is not None and eval_split.no_holdout:
        caveats.append(
            "HOLDOUT DISABLED: all validated eval cases were used in dev without a held-out split."
        )
    if holdout_record is not None:
        gap = holdout_record.dev_holdout_gap
        if gap > 0.05:
            caveats.append(
                f"Dev-vs-holdout gap caveat: final dev score (`{holdout_record.dev_final_score:.4f}`) "
                f"exceeded holdout score (`{holdout_record.final_overall_score:.4f}`) by "
                f"`{gap:+.4f}`; part of the dev gain may reflect eval-set fitting."
            )
    if repeat_eval_stats is not None and repeat_eval_stats.repeats > 1:
        caveats.append(
            f"Repeated final evaluation variance (--repeat-eval {repeat_eval_stats.repeats}, cache bypassed): "
            f"min={repeat_eval_stats.min_score:.4f}, max={repeat_eval_stats.max_score:.4f}, "
            f"mean={repeat_eval_stats.mean_score:.4f}, std_dev={repeat_eval_stats.std_dev:.4f}."
        )

    is_degraded = bool(degraded_start or run_meta.get("degraded_start", False))
    if is_degraded:
        caveats.insert(
            0,
            "DEGRADED-START NOTICE: `agent_v0` was artificially degraded via `--degrade-start` "
            "(`top_k=1`, smaller `chunk_overlap`, vague grounding and refusal sections) solely to "
            "demonstrate optimizer recovery behavior; v0 is NOT a factory-quality baseline.",
        )

    # Optional executive summary narrative (skipped cleanly if budget exhausted or offline).
    narrative = (
        f"Run `{run_id}` finished with overall score `{final_summary.overall_score:.4f}` "
        f"and pass rate `{final_summary.pass_rate:.4f}` across {len(final_results)} evaluated cases "
        f"after {len(logs)} optimizer iteration(s) (stop reason: {stop_reason}). "
        f"{len(failing_results)} failing case(s) remain; review Caveats and Known Limitations "
        f"before relying on synthetic metrics."
    )
    if llm_client is not None and not budget_exhausted and "budget" not in stop_reason.lower():
        u_before = llm_client.usage.model_copy(deep=True)
        t_narr_start = time.perf_counter()
        try:
            prompt = load_prompt(
                "report_narrative",
                brief=redact_secrets(brief),
                stop_reason=stop_reason,
                overall_score=f"{final_summary.overall_score:.4f}",
                pass_rate=f"{final_summary.pass_rate:.4f}",
                iterations_count=str(len(logs)),
                remaining_failures_count=str(len(failing_results)),
                key_caveats=" | ".join(caveats[:4]),
            )
            generated = llm_client.generate_text(prompt, role="generator", temperature=0.2)
            if generated and generated.strip():
                narrative = redact_secrets(generated.strip())
        except (BudgetExceededError, LLMCallError) as exc:
            logger.warning("Skipping LLM narrative generation: %s", exc)
            if isinstance(exc, BudgetExceededError):
                caveats.append(f"Narrative generation skipped due to budget cap ({exc}).")
        finally:
            narr_wall_delta = max(0.0, time.perf_counter() - t_narr_start)
            u_after = llm_client.usage
            d_calls = max(0, u_after.llm_calls - u_before.llm_calls)
            d_in = max(0, u_after.input_tokens - u_before.input_tokens)
            d_out = max(0, u_after.output_tokens - u_before.output_tokens)
            d_tot = max(0, u_after.total_tokens - u_before.total_tokens)
            d_cache = max(0, u_after.cache_hits - u_before.cache_hits)
            usage_meta = dict(run_meta.get("usage") or {})
            budget_meta = dict(run_meta.get("budget") or {})
            if usage_meta:
                usage_meta["llm_calls"] = int(usage_meta.get("llm_calls", 0)) + d_calls
                usage_meta["input_tokens"] = int(usage_meta.get("input_tokens", 0)) + d_in
                usage_meta["output_tokens"] = int(usage_meta.get("output_tokens", 0)) + d_out
                usage_meta["total_tokens"] = int(usage_meta.get("total_tokens", 0)) + d_tot
                usage_meta["cache_hits"] = int(usage_meta.get("cache_hits", 0)) + d_cache
            else:
                usage_meta = u_after.model_dump(mode="json")
            run_meta["usage"] = usage_meta
            if budget_meta:
                budget_meta["llm_calls_used"] = usage_meta.get("llm_calls", 0)
                budget_meta["tokens_used"] = usage_meta.get("total_tokens", 0)
                run_meta["budget"] = budget_meta
            if "wall_clock_seconds" in run_meta:
                run_meta["wall_clock_seconds"] = round(
                    float(run_meta.get("wall_clock_seconds") or 0.0) + narr_wall_delta, 3
                )

    degraded_banner = (
        [
            "> [!IMPORTANT]",
            "> **DEGRADED-START RUN (`degraded_start: true`)**: `agent_v0` in this run was artificially weakened via `--degrade-start` (`top_k=1`, smaller `chunk_overlap`, vague grounding/refusal rules) exclusively to demonstrate optimizer recovery. Do not treat `v0` as factory-default quality.",
            "",
        ]
        if is_degraded
        else []
    )
    sections: list[str] = [
        f"# ForgeAI Run Report: `{run_id}`",
        "",
        *degraded_banner,
        "### Executive Summary",
        "",
        narrative,
        "",
        "## 1. Requirements Summary and Assumptions",
        "",
        f"- **Brief**: {redact_secrets(brief.strip())}",
        f"- **Scope**: {redact_secrets(requirements.scope)}",
        f"- **Audience**: {redact_secrets(requirements.audience)}",
        f"- **Tone**: {redact_secrets(requirements.tone)}",
        "",
        "**Must Answer:**",
        *_format_bullets(requirements.must_answer),
        "",
        "**Must Refuse:**",
        *_format_bullets(requirements.must_refuse),
        "",
        "**Clarifications:**",
    ]
    if requirements.clarifications:
        for clar in requirements.clarifications:
            sections.append(
                f"- Q: {redact_secrets(clar.q)} -> A: {redact_secrets(clar.a)}"
            )
    else:
        sections.append("- None.")

    sections.extend(["", "**Assumptions:**", *_format_bullets(requirements.assumptions), ""])

    # Section 2: Groundability Findings
    sections.extend(
        [
            "## 2. Groundability Findings",
            "",
            f"- **Embedding Similarity Threshold**: `{groundability.similarity_threshold:.2f}`",
            f"- **Supported Topics**: `{groundability.supported_count}`",
            f"- **Ungrounded Topics**: `{groundability.ungrounded_count}`",
            f"- **Partial / Borderline Topics**: `{groundability.partial_count}`",
            "",
            "| Topic | Status | Top Score | Verdict | Explanation |",
            "|---|---|---:|---|---|",
        ]
    )
    if groundability.topics:
        for t in groundability.topics:
            expl = _truncate_clean(redact_secrets(t.explanation).replace("|", "/"), 140)
            sections.append(
                f"| {redact_secrets(t.topic).replace('|', '/')} | `{t.status}` | "
                f"{t.top_score:.3f} | `{t.llm_verdict}` | {expl} |"
            )
    else:
        sections.append("| *(none)* | - | 0.000 | - | No topics extracted. |")

    if warnings:
        sections.extend(["", "**Corpus / Ingestion Warnings:**", *_format_bullets(warnings)])
    sections.append("")

    # Section 3: Agent Definition and Tool Selection
    sections.extend(["## 3. Agent Definition and Tool Selection", ""])
    if final_agent is not None:
        ret = final_agent.retrieval
        oc = final_agent.output_contract
        sections.extend(
            [
                f"- **Agent Name**: `{final_agent.name}`",
                f"- **Final Version**: `{final_agent.version}` (versions produced: {len(agent_versions)})",
                f"- **Retrieval Config**: `chunk_size={ret.chunk_size}`, `chunk_overlap={ret.chunk_overlap}`, "
                f"`top_k={ret.top_k}`, `score_threshold={ret.score_threshold}`",
                f"- **Output Contract**: fields=`{oc.fields}`, citation=`{oc.citation_format}`, "
                f"refusal=`{oc.refusal_format}`",
                f"- **Attached Tools**: `{final_agent.tools}`",
            ]
        )
        if final_agent.tool_reasons:
            sections.append("")
            sections.append("**Tool Selection Decisions:**")
            for tname, reason in final_agent.tool_reasons.items():
                sections.append(f"- `{tname}`: {redact_secrets(reason)}")
        if final_agent.provenance.notes:
            sections.append("")
            sections.append("**Generation & Provenance Notes:**")
            sections.extend(_format_bullets(final_agent.provenance.notes))
        if gen_audit:
            rejected = gen_audit.get("rejected_tools") or {}
            if isinstance(rejected, dict) and rejected:
                sections.append("")
                sections.append("**Rejected / Excluded Tools:**")
                for tname, reason in rejected.items():
                    sections.append(f"- `{tname}`: {redact_secrets(str(reason))}")
    else:
        sections.append("- No agent definition generated before termination.")
    sections.append("")

    # Section 4: Per-Iteration Scorecard
    sections.extend(["## 4. Per-Iteration Scorecard", "", scorecard_embedded, ""])

    # Section 5: Optimization Change Log
    sections.extend(
        [
            "## 5. Optimization Change Log",
            "",
            f"- **Stop Reason**: {redact_secrets(stop_reason)}",
            f"- **Total Optimization Iterations Attempted**: `{len(logs)}`",
            "",
        ]
    )
    if logs:
        for entry in logs:
            status_tag = "ROLLED BACK" if entry.rolled_back else "KEPT"
            sections.append(
                f"- **Iteration {entry.iteration} [{status_tag}]** (`{entry.change.type}` on "
                f"`{entry.change.target or 'agent'}`): `{entry.score_before:.4f} -> {entry.score_after:.4f}` | "
                f"diff: `{redact_secrets(entry.change.diff[:140])}` | "
                f"reason: {redact_secrets(entry.reason)} | cost: `{entry.cost}`"
            )
    else:
        sections.append("- No optimizer iterations executed.")
    sections.append("")

    # Map per-case rolled-back patch counts across rejected_patch_memory / logs for Section 6 notes.
    case_reject_counts: dict[str, int] = {}
    if rejected_patch_memory:
        for rec in rejected_patch_memory:
            f_ids = rec.failures_addressed if hasattr(rec, "failures_addressed") else rec.get("failures_addressed", [])
            for cid in f_ids:
                case_reject_counts[cid] = case_reject_counts.get(cid, 0) + 1
    else:
        for entry in logs:
            if entry.rolled_back:
                for cid in entry.failures_addressed:
                    case_reject_counts[cid] = case_reject_counts.get(cid, 0) + 1

    # Section 6: What Still Fails and Why (STRICTLY ONLY non-passing cases!)
    sections.extend(["## 6. What Still Fails and Why", ""])
    if failing_results:
        for r in failing_results:
            c = case_map.get(r.case_id)
            q = redact_secrets(c.question) if c is not None else "(question unavailable)"
            cat = c.category if c is not None else "unknown"
            fcat = r.failure_category or "unclassified_failure"
            ans_preview = redact_secrets(r.answer).replace("\n", " ")[:180]
            notes_txt = redact_secrets(r.judge_notes) or "none"
            lines_case = [
                f"- **`{r.case_id}`** (`{cat}`, failure_category=`{fcat}`)",
                f"  - Question: {q}",
                f"  - Scores: `grounded={r.scores.grounded}`, `correct={r.scores.correct}`, "
                f"`refusal_ok={r.scores.refusal_ok}`, `judged_by={r.judged_by}`",
                f"  - Retrieved chunks: `{r.retrieved_chunk_ids}` | Cited: `{r.cited_sources}`",
                f"  - Judge notes: {notes_txt}",
                f"  - Answer excerpt: `{ans_preview}`",
            ]
            rej_count = case_reject_counts.get(r.case_id, 0)
            if rej_count >= 2:
                lines_case.append(
                    f"  - Persistent failure note: This case survived {rej_count} distinct rejected patches without improving."
                )
            sections.extend(lines_case)
    else:
        sections.append(
            f"- None — all {len(final_results)} evaluated cases passed in the final iteration."
        )
    if holdout_record is not None and holdout_record.results_final:
        ho_fails = [r for r in holdout_record.results_final if not _is_passing(r)]
        if ho_fails:
            sections.append("")
            sections.append("**Held-Out Set Failures (Final Agent):**")
            for r in ho_fails:
                c = case_map.get(r.case_id)
                q = redact_secrets(c.question) if c is not None else "(question unavailable)"
                cat = c.category if c is not None else "unknown"
                fcat = r.failure_category or "unclassified_failure"
                ans_preview = redact_secrets(r.answer).replace("\n", " ")[:180]
                notes_txt = redact_secrets(r.judge_notes) or "none"
                sections.extend(
                    [
                        f"- **`{r.case_id}`** (`{cat}`, holdout, failure_category=`{fcat}`)",
                        f"  - Question: {q}",
                        f"  - Scores: `grounded={r.scores.grounded}`, `correct={r.scores.correct}`, "
                        f"`refusal_ok={r.scores.refusal_ok}`, `judged_by={r.judged_by}`",
                        f"  - Judge notes: {notes_txt}",
                        f"  - Answer excerpt: `{ans_preview}`",
                    ]
                )
    sections.append("")

    # Section 7: Judge Methodology and Bias Defenses
    models_meta = run_meta.get("models") or {}
    sections.extend(
        [
            "## 7. Judge Methodology and Bias Defenses",
            "",
            f"- **Deterministic Judge Share**: `{final_summary.deterministic_share:.4f}` "
            f"(`{final_summary.judged_by_counts}`)",
            f"- **Bias Separation**: Generator=`{models_meta.get('generator', 'n/a')}`, "
            f"Agent=`{models_meta.get('agent', 'n/a')}`, Judge=`{models_meta.get('judge', 'n/a')}` "
            "(strictly enforced `JUDGE_MODEL != AGENT_MODEL`).",
            "- **Deterministic-First Pipeline**: Exact and normalized substring, unit/number-word "
            "matching, tool-number cross-checks, lexical support checks, and refusal phrase validation "
            "execute before invoking blind LLM evaluation.",
            "- **Scoring Formula**: `case_score` gates wrong refusals / contract failures to `0.0`; "
            "refusal cases score `1.0` iff `refusal_ok and grounded`; answerable/edge cases score "
            "`0.60 * correct + 0.40 * grounded`. Overall score weights buckets by "
            "`{answerable: 0.50, out_of_scope: 0.25, edge: 0.25}` renormalized over active buckets.",
            "",
        ]
    )

    # Section 8: Eval-Set Limitations
    bucket_counts: dict[str, int] = {}
    for c in evals:
        bucket_counts[c.category] = bucket_counts.get(c.category, 0) + 1
    sections.extend(
        [
            "## 8. Eval-Set Limitations",
            "",
            f"- **Total Eval Cases**: `{len(evals)}` ({bucket_counts})",
            f"- **Generation Funnel**: generated=`{drop_log.total_generated}`, "
            f"kept=`{drop_log.total_kept}`, dropped=`{drop_log.total_dropped}`",
        ]
    )
    for bname, bstats in drop_log.buckets.items():
        sections.append(
            f"  - `{bname}`: generated={bstats.generated}, kept={bstats.kept}, "
            f"dropped={bstats.dropped}, regen_rounds={bstats.regen_rounds_used}, "
            f"reasons={bstats.drop_reasons}"
        )
    if drop_log.warnings:
        sections.append("- **Generation Warnings:**")
        for w in drop_log.warnings:
            sections.append(f"  - {redact_secrets(w)}")
    if eval_split is not None:
        sections.append(
            f"- **Dev / Holdout Split**: `dev={len(eval_split.dev_ids)}`, "
            f"`holdout={len(eval_split.holdout_ids)}` (`seed={eval_split.seed}`, "
            f"`holdout_frac={eval_split.holdout_frac:.2f}`, `no_holdout={eval_split.no_holdout}`, "
            f"`tiny_fallback={eval_split.tiny_fallback}`)"
        )
        for sw in eval_split.warnings:
            sections.append(f"  - Warning: {redact_secrets(sw)}")
    if repeat_eval_stats is not None and repeat_eval_stats.repeats > 1:
        sections.append(
            f"- **Repeat-Eval Score Variance ({repeat_eval_stats.repeats}x cache bypassed)**: "
            f"`min={repeat_eval_stats.min_score:.4f}`, `max={repeat_eval_stats.max_score:.4f}`, "
            f"`mean={repeat_eval_stats.mean_score:.4f}`, `std_dev={repeat_eval_stats.std_dev:.4f}`"
        )
    sections.append("")

    # Section 9: Cost and Latency
    usage_meta = run_meta.get("usage") or {}
    budget_meta = run_meta.get("budget") or {}
    latencies = [float(r.latency_ms) for r in final_results if r.latency_ms > 0]
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p95_lat = _p95(latencies)
    wall_s = float(run_meta.get("wall_clock_seconds", 0.0) or 0.0)
    sections.extend(
        [
            "## 9. Cost and Latency",
            "",
            f"- **Wall-Clock Duration**: `{wall_s:.2f}s`",
            f"- **LLM Calls Used**: `{usage_meta.get('llm_calls', budget_meta.get('llm_calls_used', 0))}` "
            f"(cap: `{budget_meta.get('max_llm_calls', 'n/a')}`)",
            f"- **Total Tokens Used**: `{usage_meta.get('total_tokens', budget_meta.get('tokens_used', 0))}` "
            f"(input={usage_meta.get('input_tokens', 0)}, output={usage_meta.get('output_tokens', 0)}, "
            f"cap: `{budget_meta.get('max_tokens', 'n/a')}`)",
            f"- **Embedding Calls**: `{usage_meta.get('embedding_calls', 0)}` | "
            f"Cache Hits: `{usage_meta.get('cache_hits', 0)}`",
            f"- **Final Iteration Case Latency**: mean=`{mean_lat:.1f}ms`, p95=`{p95_lat:.1f}ms`",
            "",
        ]
    )

    # Section 10: Caveats and Known Limitations
    sections.extend(
        [
            "## 10. Caveats and Known Limitations",
            "",
            *_format_bullets(caveats),
            "",
        ]
    )

    if baselines is not None:
        sections.extend(render_discrimination_section(baselines))

    report_text = "\n".join(sections)
    (target_dir / "report.md").write_text(report_text, encoding="utf-8")
    return report_text


def _render_split_discrimination_lines(
    split_rep: BaselineSplitReport, threshold: float
) -> list[str]:
    label = "Dev" if split_rep.split == "dev" else "Holdout"
    lines = [
        f"### {label} Split Discrimination",
        "",
        f"- **Final Agent ({label})**: `{split_rep.final_agent_score:.4f}`",
        f"- **Best Weak Baseline ({label})**: `{split_rep.best_baseline_name}` (`{split_rep.best_baseline_score:.4f}`)",
        f"- **Discrimination Gap ({label})**: `{split_rep.discrimination_gap:+.4f}` (threshold `{threshold:.2f}`)",
    ]
    if split_rep.low_discrimination_warning:
        lines.append(
            f"- **LOW DISCRIMINATION WARNING ({label})**: gap `{split_rep.discrimination_gap:+.4f}` is below "
            f"`{threshold:.2f}`; this {split_rep.split} eval set may be too easy to distinguish strong agents from weak baselines."
        )
    lines.extend(
        [
            "",
            f"| Baseline ({label}) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for bname, entry in split_rep.baselines.items():
        lines.append(
            f"| `{bname}` | {entry.description} | {entry.overall_score:.4f} | "
            f"{entry.pass_rate:.4f} | {entry.grounded_rate:.4f} | {entry.refusal_accuracy:.4f} |"
        )
    lines.append("")
    return lines


def render_discrimination_section(baselines: BaselinesSummary) -> list[str]:
    """Render Section 11 (`Eval Difficulty & Baseline Discrimination`) Markdown lines."""
    lines: list[str] = [
        "## 11. Eval Difficulty & Baseline Discrimination",
        "",
        f"- **Configured Discrimination Threshold**: `{baselines.threshold:.2f}` | "
        f"**Baseline Eval Calls**: `{baselines.llm_calls}` (`cache_hits={baselines.cache_hits}`)",
        "",
    ]
    if baselines.dev is not None:
        lines.extend(_render_split_discrimination_lines(baselines.dev, baselines.threshold))
    if baselines.holdout is not None:
        lines.extend(_render_split_discrimination_lines(baselines.holdout, baselines.threshold))
    if baselines.warnings:
        lines.append("**Discrimination Warnings:**")
        lines.extend(_format_bullets(baselines.warnings))
        lines.append("")
    return lines


def upsert_discrimination_section(report_path: Path | str, baselines: BaselinesSummary) -> None:
    """Replace or append Section 11 (`Eval Difficulty & Baseline Discrimination`) in `report.md`."""
    p = Path(report_path)
    text = p.read_text(encoding="utf-8")
    sec_text = "\n".join(render_discrimination_section(baselines)).rstrip() + "\n"
    pattern = re.compile(
        r"^##\s+11\.\s+Eval Difficulty & Baseline Discrimination.*?(?=^##\s+|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    if pattern.search(text):
        updated = pattern.sub(sec_text, text).rstrip() + "\n"
    else:
        updated = text.rstrip() + "\n\n" + sec_text
    p.write_text(updated, encoding="utf-8")
