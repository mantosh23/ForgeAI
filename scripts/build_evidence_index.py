"""Programmatically build `docs/EVIDENCE.md` directly from run artifacts under `runs/*`."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forgeai.stages.judge import build_eval_summary
from forgeai.schemas import CaseResult, EvalCase

RUN_SCENARIO_MAP: dict[str, tuple[str, str, str]] = {
    "demo_run_1": (
        "Workplace Policy & Benefits",
        "examples/demo_1_workplace_policy/brief.txt",
        "examples/demo_1_workplace_policy/docs",
    ),
    "demo_run_2": (
        "Maritime Operations & Spares",
        "examples/demo_2_maritime_ops/brief.txt",
        "examples/demo_2_maritime_ops/docs",
    ),
    "unseen_run_u1": (
        "IT Helpdesk SOPs (U1)",
        "examples/u1_it_helpdesk_sop/brief.txt",
        "examples/u1_it_helpdesk_sop/docs",
    ),
    "unseen_run_u2": (
        "Civic Transit Rules (U2)",
        "examples/u2_civic_transit_rules/brief.txt",
        "examples/u2_civic_transit_rules/docs",
    ),
    "unseen_run_u3": (
        "Electronics Component Lab (U3)",
        "examples/u3_electronics_component_kit/brief.txt",
        "examples/u3_electronics_component_kit/docs",
    ),
    "weak_start_demo": (
        "Workplace Policy (Degraded Start + Hard Evals)",
        "examples/demo_1_workplace_policy/brief.txt",
        "examples/demo_1_workplace_policy/docs",
    ),
}


def _clean_sentence_or_word_truncate(text: str, max_len: int = 120) -> str:
    """Shorten text cleanly on a sentence or word boundary without splitting parentheses or quotes."""
    cleaned = " ".join(str(text).strip().split())
    if not cleaned:
        return ""
    first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
    candidate = first_sentence if len(first_sentence) <= max_len else cleaned
    if len(candidate) <= max_len:
        return candidate
    cut = candidate[: max_len - 3].rsplit(" ", 1)[0].rstrip(",;:")
    return (cut or candidate[: max_len - 3]) + "..."


def _safe_balance_parens_and_quotes(text: str) -> str:
    """Ensure rendered table cell has balanced parentheses and double quotes."""
    if text.count("(") > text.count(")"):
        text = text + ")" * (text.count("(") - text.count(")"))
    if text.count('"') % 2 == 1:
        text = text + '"'
    return text


def extract_run_evidence_row(run_dir: Path) -> dict[str, Any]:
    """Read exact run metrics solely from persisted artifacts in `run_dir`."""
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    req_data = json.loads((run_dir / "requirements.json").read_text(encoding="utf-8"))
    ground = json.loads((run_dir / "groundability.json").read_text(encoding="utf-8"))
    gen_audit = json.loads((run_dir / "generation_audit.json").read_text(encoding="utf-8"))
    drop_log = json.loads((run_dir / "evalgen_drop_log.json").read_text(encoding="utf-8"))
    evals = [
        EvalCase.model_validate(item)
        for item in json.loads((run_dir / "evals.json").read_text(encoding="utf-8"))
    ]
    eval_split = json.loads((run_dir / "eval_split.json").read_text(encoding="utf-8"))
    iter_logs = json.loads((run_dir / "iteration_log.json").read_text(encoding="utf-8"))
    opt_sum_path = run_dir / "optimizer_summary.json"
    opt_sum = json.loads(opt_sum_path.read_text(encoding="utf-8")) if opt_sum_path.is_file() else {}
    holdout = json.loads((run_dir / "holdout_results.json").read_text(encoding="utf-8"))

    run_id = str(meta.get("run_id") or run_dir.name)
    domain_label, brief_path, docs_path = RUN_SCENARIO_MAP.get(
        run_id, (run_id, "brief.txt", str(meta.get("docs_dir") or "docs"))
    )

    tools = list(gen_audit.get("selected_tools") or [])
    tool_reasons = gen_audit.get("tool_reasons") or {}
    tool_quotes = gen_audit.get("tool_quotes") or {}
    if tools:
        tool_parts: list[str] = []
        for t in tools:
            quote = " ".join(str(tool_quotes.get(t, "")).strip().split())
            reason_one = _clean_sentence_or_word_truncate(str(tool_reasons.get(t, "")), max_len=110)
            if quote and reason_one:
                part = f"`{t}` (quote: \"{quote}\"; {reason_one})"
            elif quote:
                part = f"`{t}` (quote: \"{quote}\")"
            elif reason_one:
                part = f"`{t}` ({reason_one})"
            else:
                part = f"`{t}`"
            tool_parts.append(_safe_balance_parens_and_quotes(part))
        tools_str = ", ".join(tool_parts)
    else:
        tools_str = "`none` (document-grounded RAG only)"

    approved = bool(meta.get("approve", False))
    approval_obj = req_data.get("approval") if isinstance(req_data, dict) else None
    if approved:
        if isinstance(approval_obj, dict) and "edited" in approval_obj:
            ed_flag = "yes" if approval_obj.get("edited") else "no"
            checkpoint_str = f"yes (edited: {ed_flag})"
        else:
            checkpoint_str = "yes (edited: no)"
    else:
        checkpoint_str = "no"

    ungrounded = [
        str(t.get("topic", ""))
        for t in ground.get("topics", [])
        if isinstance(t, dict) and t.get("status") == "ungrounded"
    ]
    ungrounded_str = ", ".join(f"`{u}`" for u in ungrounded) if ungrounded else "None flagged"

    kept = int(drop_log.get("total_kept", len(evals)))
    dropped = int(drop_log.get("total_dropped", 0))
    dev_count = len(eval_split.get("dev_ids") or [])
    holdout_count = len(eval_split.get("holdout_ids") or [])

    # Compute exact dev trajectory from results_iter_0 + iteration_log
    res0 = [
        CaseResult.model_validate(r)
        for r in json.loads((run_dir / "results_iter_0.json").read_text(encoding="utf-8"))
    ]
    eval_by_id = {e.id: e for e in evals}
    pairs0 = [(eval_by_id[r.case_id], r) for r in res0 if r.case_id in eval_by_id]
    v0_dev = round(build_eval_summary(pairs0).overall_score, 4) if pairs0 else float(holdout.get("dev_v0_score", 0.0))

    traj = [f"{v0_dev:.4f}"]
    rollbacks = 0
    for entry in iter_logs:
        score_after = float(entry.get("score_after", 0.0))
        rb = bool(entry.get("rolled_back", False))
        if rb:
            rollbacks += 1
            traj.append(f"{score_after:.4f}(RB)")
        else:
            traj.append(f"{score_after:.4f}")
    dev_traj_str = " -> ".join(traj)

    h_v0 = float(holdout["v0_overall_score"])
    h_final = float(holdout["final_overall_score"])
    gap = float(holdout["dev_holdout_gap"])

    usage = meta.get("usage") or {}
    llm_calls = int(usage.get("llm_calls", 0))
    emb_calls = int(usage.get("embedding_calls", 0))
    cache_hits = int(usage.get("cache_hits", 0))
    wall_s = float(meta.get("wall_clock_seconds", 0.0))

    accepted_it = max(
        [0] + [int(e["iteration"]) for e in iter_logs if not e.get("rolled_back")]
    )
    accepted_res = json.loads(
        (run_dir / f"results_iter_{accepted_it}.json").read_text(encoding="utf-8")
    )
    dev_fails = [
        f"{r['case_id']} ({r['failure_category']})"
        for r in accepted_res
        if r.get("failure_category")
    ]
    holdout_fails = [
        f"{r['case_id']} ({r['failure_category']})"
        for r in holdout.get("results_final", [])
        if r.get("failure_category")
    ]
    if not dev_fails and not holdout_fails:
        fail_summary = "0 failing cases in final dev and holdout sets (synthetic sample conformance only)."
    else:
        parts = []
        if dev_fails:
            parts.append("dev: " + ", ".join(dev_fails))
        if holdout_fails:
            parts.append("holdout: " + ", ".join(holdout_fails))
        fail_summary = "Remaining failures — " + "; ".join(parts) + "."

    # Count docs cleanly without calling external state
    doc_dir_path = REPO_ROOT / docs_path
    doc_count = (
        len([p for p in doc_dir_path.rglob("*") if p.is_file() and not p.name.startswith(".")])
        if doc_dir_path.is_dir()
        else 0
    )

    bl_path = run_dir / "baselines.json"
    baseline_str = "n/a"
    if bl_path.is_file():
        try:
            bl_data = json.loads(bl_path.read_text(encoding="utf-8"))
            bparts: list[str] = []
            for skey, sshort in (("dev", "dev"), ("holdout", "ho")):
                sp = bl_data.get(skey)
                if isinstance(sp, dict):
                    wflag = "!" if sp.get("low_discrimination_warning") else ""
                    bparts.append(
                        f"{sshort}: `{sp.get('best_baseline_name')}` {float(sp.get('best_baseline_score', 0.0)):.4f} "
                        f"(`{float(sp.get('discrimination_gap', 0.0)):+.4f}{wflag}`)"
                    )
            if bparts:
                baseline_str = "; ".join(bparts)
        except Exception:
            baseline_str = "corrupt"

    return {
        "run_id": run_id,
        "domain": domain_label,
        "brief_path": brief_path,
        "docs_path": docs_path,
        "doc_count": doc_count,
        "tools_str": tools_str,
        "ungrounded_str": ungrounded_str,
        "kept": kept,
        "dropped": dropped,
        "dev_count": dev_count,
        "holdout_count": holdout_count,
        "dev_traj_str": dev_traj_str,
        "h_v0": h_v0,
        "h_final": h_final,
        "gap": gap,
        "rollbacks": rollbacks,
        "llm_calls": llm_calls,
        "emb_calls": emb_calls,
        "cache_hits": cache_hits,
        "wall_s": wall_s,
        "fail_summary": fail_summary,
        "approve": bool(meta.get("approve", False)),
        "degraded_start": bool(meta.get("degraded_start", False)),
        "hard_evals": bool(meta.get("hard_evals", False)),
        "baselines_enabled": bool(meta.get("baselines_enabled", bl_path.is_file())),
        "baseline_str": baseline_str,
        "checkpoint_str": checkpoint_str,
        "opt_stop_reason": str(opt_sum.get("stop_reason") or meta.get("stop_reason") or ""),
    }


def build_evidence_markdown(runs_root: Path = REPO_ROOT / "runs") -> str:
    """Render portable `docs/EVIDENCE.md` from all verified run directories under `runs_root`."""
    run_dirs = sorted(
        p for p in runs_root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    rows = [extract_run_evidence_row(rdir) for rdir in run_dirs]

    lines: list[str] = [
        "# ForgeAI Committed Evidence Index",
        "",
        "> Auto-generated directly from committed artifacts under `runs/*` via `scripts/build_evidence_index.py`.",
        "",
        "## Summary Matrix",
        "",
        "| Run | Domain | Docs | Tools Attached | Ungrounded Topics | Evals Kept / Dropped (Dev/Hold) | Dev Trajectory | Holdout (`v0 -> final`) | Gap | Best Baseline / Gap | Rollbacks | Human Checkpoint | LLM Calls (Cache Hits) | Wall Clock | What Still Fails and Why |",
        "|---|---|---:|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['run_id']}` | {r['domain']} | {r['doc_count']} | {r['tools_str']} | "
            f"{r['ungrounded_str']} | {r['kept']} / {r['dropped']} ({r['dev_count']}/{r['holdout_count']}) | "
            f"`{r['dev_traj_str']}` | `{r['h_v0']:.4f} -> {r['h_final']:.4f}` | `{r['gap']:+.4f}` | "
            f"{r['baseline_str']} | {r['rollbacks']} | {r['checkpoint_str']} | {r['llm_calls']} ({r['cache_hits']}) | `{r['wall_s']:.2f}s` | {r['fail_summary']} |"
        )

    lines.extend(["", "## Exact Reproduction Commands", ""])
    for r in rows:
        extra_flags = ""
        if r.get("approve"):
            extra_flags += " --approve"
        if r.get("degraded_start"):
            extra_flags += " --degrade-start"
        if r.get("hard_evals"):
            extra_flags += " --hard-evals"
        if r.get("baselines_enabled"):
            extra_flags += " --baselines"
        lines.append(
            f"- **`{r['run_id']}`**: `python forge.py --brief @{r['brief_path']} --docs {r['docs_path']} "
            f"--run-name {r['run_id']} --auto{extra_flags} --no-cache`"
        )
    lines.extend(
        [
            "",
            "Interactive human-checkpoint verification example (`--approve`):",
            "```bash",
            "python forge.py --brief @examples/demo_1_workplace_policy/brief.txt "
            "--docs examples/demo_1_workplace_policy/docs --run-name demo_run_1_checkpoint --auto --approve --no-cache",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate docs/EVIDENCE.md from runs/* artifacts.")
    parser.add_argument("--runs-root", default=str(REPO_ROOT / "runs"))
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "EVIDENCE.md"))
    args = parser.parse_args(argv)

    md = build_evidence_markdown(Path(args.runs_root))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote evidence index to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
