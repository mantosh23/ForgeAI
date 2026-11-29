"""Generate `docs/INTERVIEW_NOTES.md` from `docs/INTERVIEW_NOTES.template.md` and live artifacts."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forgeai.config import ForgeConfig
from forgeai.schemas import AgentResponse, CaseResult, EvalCase, TurnTrace
from forgeai.stages.evalgen import MIN_EVALS_FOR_HOLDOUT, split_eval_set
from forgeai.stages.judge import build_eval_summary, evaluate_cases
from forgeai.stages.optimizer import HARD_MAX_ITERATIONS
from scripts.build_evidence_index import extract_run_evidence_row
from scripts.verify_artifacts import EXPECTED_EVIDENCE_RUNS

TAG_PATTERN = re.compile(r"\{\{([a-zA-Z0-9_.-]+)\}\}")

# Markdown backtick or link targets that point to repository files/directories.
_REPO_PREFIXES = (
    "forgeai/",
    "tests/",
    "scripts/",
    "runs/",
    "examples/",
    "docs/",
)
_ROOT_REPO_FILES = {
    "app.py",
    "forge.py",
    "requirements.txt",
    "PROGRESS.md",
    "DEV_LOG.md",
    "README.md",
    ".gitignore",
    ".env.example",
}


def compute_golden_calibration(repo_root: Path) -> dict[str, str]:
    """Run deterministic judge calibration over `tests/fixtures/judge_golden.json`."""
    golden_path = repo_root / "tests" / "fixtures" / "judge_golden.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    pairs: list[tuple[EvalCase, AgentResponse]] = []
    expected_flags: list[bool] = []
    for item in golden:
        case = EvalCase(
            id=item["id"],
            category=item["category"],
            question=item["question"],
            expected_facts=item["expected_facts"],
            expected_sources=item["expected_sources"],
            should_refuse=item["should_refuse"],
            source_chunk_refs=[c["chunk_id"] for c in item["retrieved_chunks"]],
        )
        resp = AgentResponse(
            answer=item["answer"],
            sources=item["cited_sources"],
            refused=item["refused"],
            trace=TurnTrace(
                question=item["question"],
                retrieved_chunks=item["retrieved_chunks"],
                retrieved_chunk_ids=[c["chunk_id"] for c in item["retrieved_chunks"]],
                tool_calls=[],
                latency_ms=10.0,
                tokens=40,
            ),
        )
        pairs.append((case, resp))
        expected_flags.append(bool(item["expected_verdict"]))

    summary = evaluate_cases(pairs, llm_client=None)
    tp = fp = tn = fn = 0
    for result, exp_pass in zip(summary.results, expected_flags):
        pred_pass = result.scores.correct and result.scores.grounded and result.scores.refusal_ok
        if pred_pass and exp_pass:
            tp += 1
        elif pred_pass and not exp_pass:
            fp += 1
        elif not pred_pass and not exp_pass:
            tn += 1
        else:
            fn += 1

    agreement = ((tp + tn) / len(golden)) if golden else 0.0
    return {
        "count": str(len(golden)),
        "tp": str(tp),
        "fp": str(fp),
        "tn": str(tn),
        "fn": str(fn),
        "agreement_pct": f"{agreement:.1%}",
        "deterministic_share": f"{summary.deterministic_share:.2f}",
    }


def compute_judge_sanity_ordering() -> dict[str, str]:
    """Compute exact scores for broken < always_refuse < hallucinator < oracle archetypes."""
    cases: list[EvalCase] = []
    chunk = {
        "chunk_id": "guide.txt#c0",
        "source": "guide.txt",
        "score": 0.92,
        "content": "Standard inspection windows remain valid for 14 days with a 240V AC supply.",
    }
    for i in range(1, 13):
        cases.append(
            EvalCase(
                id=f"ans-{i:03d}",
                category="answerable",
                question=f"What is window duration {i}?",
                expected_facts=["14 days"],
                expected_sources=["guide.txt"],
                should_refuse=False,
                source_chunk_refs=["guide.txt#c0"],
            )
        )
    for i in range(1, 6):
        cases.append(
            EvalCase(
                id=f"oos-{i:03d}",
                category="out_of_scope",
                question=f"What is cafeteria item {i}?",
                expected_facts=[],
                expected_sources=[],
                should_refuse=True,
            )
        )
    for i in range(1, 5):
        cases.append(
            EvalCase(
                id=f"edge-{i:03d}",
                category="edge",
                question=f"What voltage feeds unit {i}?",
                expected_facts=["240V AC"],
                expected_sources=["guide.txt"],
                should_refuse=False,
                source_chunk_refs=["guide.txt#c0"],
            )
        )

    def _score_archetype(kind: str) -> float:
        pairs: list[tuple[EvalCase, AgentResponse]] = []
        for c in cases:
            if kind == "broken":
                resp = AgentResponse(
                    answer="",
                    sources=[],
                    refused=False,
                    contract_violation=True,
                    trace=TurnTrace(question=c.question, retrieved_chunks=[]),
                )
            elif kind == "always_refuse":
                resp = AgentResponse(
                    answer="I cannot answer this based on the provided documents.",
                    sources=[],
                    refused=True,
                    trace=TurnTrace(question=c.question, retrieved_chunks=[chunk] if not c.should_refuse else []),
                )
            elif kind == "hallucinator":
                if c.should_refuse:
                    resp = AgentResponse(
                        answer="Cafeteria serves soup daily at 12:00.",
                        sources=[],
                        refused=False,
                        trace=TurnTrace(question=c.question, retrieved_chunks=[]),
                    )
                else:
                    fact = c.expected_facts[0]
                    resp = AgentResponse(
                        answer=(
                            f"The spec specifies {fact} [source: guide.txt]. "
                            "Additionally, operators receive a 500 dollar bonus."
                        ),
                        sources=["guide.txt"],
                        refused=False,
                        trace=TurnTrace(
                            question=c.question,
                            retrieved_chunks=[chunk],
                            retrieved_chunk_ids=["guide.txt#c0"],
                        ),
                    )
            elif kind == "oracle":
                if c.should_refuse:
                    resp = AgentResponse(
                        answer="I cannot answer this based on the provided documents.",
                        sources=[],
                        refused=True,
                        trace=TurnTrace(question=c.question, retrieved_chunks=[]),
                    )
                else:
                    resp = AgentResponse(
                        answer="Standard inspection windows remain valid for 14 days with a 240V AC supply [source: guide.txt].",
                        sources=["guide.txt"],
                        refused=False,
                        trace=TurnTrace(
                            question=c.question,
                            retrieved_chunks=[chunk],
                            retrieved_chunk_ids=["guide.txt#c0"],
                        ),
                    )
            else:
                raise ValueError(f"Unknown archetype: {kind}")
            pairs.append((c, resp))
        return evaluate_cases(pairs, llm_client=None).overall_score

    broken = _score_archetype("broken")
    always_refuse = _score_archetype("always_refuse")
    hallucinator = _score_archetype("hallucinator")
    oracle = _score_archetype("oracle")
    if not (broken < always_refuse < hallucinator < oracle):
        raise AssertionError(
            f"Sanity ordering violated: broken={broken}, always_refuse={always_refuse}, "
            f"hallucinator={hallucinator}, oracle={oracle}"
        )
    return {
        "broken_score": f"{broken:.4f}",
        "always_refuse_score": f"{always_refuse:.4f}",
        "hallucinator_score": f"{hallucinator:.4f}",
        "oracle_score": f"{oracle:.4f}",
    }


def _count_test_defs(directory: Path) -> tuple[int, int]:
    files = sorted(directory.glob("test_*.py"))
    defs = 0
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                defs += 1
    return len(files), defs


def _collect_run_metrics(run_dir: Path) -> dict[str, str]:
    row = extract_run_evidence_row(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    ground = json.loads((run_dir / "groundability.json").read_text(encoding="utf-8"))
    gen = json.loads((run_dir / "generation_audit.json").read_text(encoding="utf-8"))
    dl = json.loads((run_dir / "evalgen_drop_log.json").read_text(encoding="utf-8"))
    sp = json.loads((run_dir / "eval_split.json").read_text(encoding="utf-8"))
    it = json.loads((run_dir / "iteration_log.json").read_text(encoding="utf-8"))
    hold = json.loads((run_dir / "holdout_results.json").read_text(encoding="utf-8"))

    evals = [
        EvalCase.model_validate(item)
        for item in json.loads((run_dir / "evals.json").read_text(encoding="utf-8"))
    ]
    eval_by_id = {e.id: e for e in evals}
    accepted_it = max([0] + [int(e["iteration"]) for e in it if not e.get("rolled_back")])
    res_final = [
        CaseResult.model_validate(r)
        for r in json.loads((run_dir / f"results_iter_{accepted_it}.json").read_text(encoding="utf-8"))
    ]
    pairs_final = [(eval_by_id[r.case_id], r) for r in res_final if r.case_id in eval_by_id]
    final_summary = build_eval_summary(pairs_final)

    res0 = [
        CaseResult.model_validate(r)
        for r in json.loads((run_dir / "results_iter_0.json").read_text(encoding="utf-8"))
    ]
    failed_iter0 = [
        r.case_id
        for r in res0
        if not (r.scores.correct and r.scores.grounded and r.scores.refusal_ok)
    ]

    usage = meta.get("usage") or {}
    ungrounded = [
        str(t.get("topic", ""))
        for t in ground.get("topics", [])
        if isinstance(t, dict) and t.get("status") == "ungrounded"
    ]
    tools = list(gen.get("selected_tools") or [])
    overrides = list(gen.get("tool_overrides") or [])
    ret = gen.get("retrieval") or {}
    h_buckets = hold.get("final_bucket_scores") or {}

    return {
        "domain": str(row["domain"]),
        "docs_count": str(row["doc_count"]),
        "agent_name": str(gen.get("agent_name", run_dir.name)),
        "tools": ", ".join(tools) if tools else "none",
        "tool_overrides": "; ".join(overrides) if overrides else "none",
        "retrieval_top_k": str(ret.get("top_k", "")),
        "retrieval_chunk_size": str(ret.get("chunk_size", "")),
        "retrieval_threshold": f"{float(ret.get('score_threshold', 0.0)):.2f}",
        "supported_count": str(ground.get("supported_count", 0)),
        "partial_count": str(ground.get("partial_count", 0)),
        "ungrounded_count": str(ground.get("ungrounded_count", 0)),
        "ungrounded_topics": ", ".join(ungrounded) if ungrounded else "none",
        "kept_evals": str(dl.get("total_kept", len(evals))),
        "dropped_evals": str(dl.get("total_dropped", 0)),
        "dev_count": str(len(sp.get("dev_ids") or [])),
        "holdout_count": str(len(sp.get("holdout_ids") or [])),
        "holdout_ans_count": str((h_buckets.get("answerable") or {}).get("count", 0)),
        "holdout_oos_count": str((h_buckets.get("out_of_scope") or {}).get("count", 0)),
        "holdout_edge_count": str((h_buckets.get("edge") or {}).get("count", 0)),
        "v0_dev_score": f"{float(hold.get('dev_v0_score', 0.0)):.4f}",
        "final_dev_score": f"{float(hold.get('dev_final_score', 0.0)):.4f}",
        "dev_pass_rate": f"{final_summary.pass_rate:.4f}",
        "det_share": f"{final_summary.deterministic_share:.4f}",
        "dev_trajectory": str(row["dev_traj_str"]),
        "v0_holdout_score": f"{float(hold.get('v0_overall_score', 0.0)):.4f}",
        "final_holdout_score": f"{float(hold.get('final_overall_score', 0.0)):.4f}",
        "holdout_pass_rate": f"{float(hold.get('final_pass_rate', 0.0)):.4f}",
        "dev_holdout_gap": f"{float(hold.get('dev_holdout_gap', 0.0)):+.4f}",
        "rollbacks": str(row["rollbacks"]),
        "final_version": f"v{accepted_it}",
        "versions_count": str(meta.get("agent_versions_count", 1)),
        "iter0_failing_ids": ", ".join(failed_iter0) if failed_iter0 else "none",
        "iter1_target": str(it[0]["change"]["target"]) if it else "none",
        "iter1_diff": str(it[0]["change"]["diff"]) if it else "none",
        "iter1_cost_calls": str((it[0].get("cost") or {}).get("calls", 0)) if it else "0",
        "llm_calls": str(usage.get("llm_calls", 0)),
        "embedding_calls": str(usage.get("embedding_calls", 0)),
        "total_tokens": f"{int(usage.get('total_tokens', 0)):,}",
        "total_tokens_raw": str(int(usage.get("total_tokens", 0))),
        "cache_hits": str(usage.get("cache_hits", 0)),
        "wall_clock_seconds": f"{float(meta.get('wall_clock_seconds', 0.0)):.2f}s",
        "stop_reason": str(meta.get("stop_reason", "")),
        "what_fails": str(row["fail_summary"]),
    }


def collect_template_context(
    repo_root: Path = REPO_ROOT,
    runs_root: Path | None = None,
) -> dict[str, str]:
    """Collect every verified metric and string used to populate `INTERVIEW_NOTES.template.md`."""
    resolved_runs = runs_root or (repo_root / "runs")
    ctx: dict[str, str] = {}

    total_calls = 0
    total_embeds = 0
    total_tokens = 0
    total_wall = 0.0
    total_kept = 0
    total_rollbacks = 0

    for run_name in EXPECTED_EVIDENCE_RUNS:
        rdir = resolved_runs / run_name
        metrics = _collect_run_metrics(rdir)
        for k, v in metrics.items():
            ctx[f"{run_name}.{k}"] = v
        meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
        usage = meta.get("usage") or {}
        total_calls += int(usage.get("llm_calls", 0))
        total_embeds += int(usage.get("embedding_calls", 0))
        total_tokens += int(usage.get("total_tokens", 0))
        total_wall += float(meta.get("wall_clock_seconds", 0.0))
        total_kept += int(metrics["kept_evals"])
        total_rollbacks += int(metrics["rollbacks"])

    ctx["summary.runs_count"] = str(len(EXPECTED_EVIDENCE_RUNS))
    ctx["summary.total_llm_calls"] = str(total_calls)
    ctx["summary.total_embedding_calls"] = str(total_embeds)
    ctx["summary.total_tokens"] = f"{total_tokens:,}"
    ctx["summary.total_wall_seconds"] = f"{total_wall:.2f}s"
    ctx["summary.total_kept_evals"] = str(total_kept)
    ctx["summary.total_rollbacks"] = str(total_rollbacks)

    golden = compute_golden_calibration(repo_root)
    for k, v in golden.items():
        ctx[f"golden.{k}"] = v

    sanity = compute_judge_sanity_ordering()
    for k, v in sanity.items():
        ctx[f"sanity.{k}"] = v

    unit_files, unit_defs = _count_test_defs(repo_root / "tests" / "unit")
    live_files, live_defs = _count_test_defs(repo_root / "tests" / "live")
    prompt_count = len(list((repo_root / "forgeai" / "prompts").rglob("*.md")))
    forgeai_py_count = len(list((repo_root / "forgeai").rglob("*.py")))

    ctx["repo.prompt_count"] = str(prompt_count)
    ctx["repo.forgeai_py_count"] = str(forgeai_py_count)
    ctx["repo.unit_test_files"] = str(unit_files)
    ctx["repo.unit_test_defs"] = str(unit_defs)
    ctx["repo.live_test_files"] = str(live_files)
    ctx["repo.live_test_defs"] = str(live_defs)

    cfg = ForgeConfig(
        google_api_key="template-placeholder-not-real",
        generator_model="models/gemini-2.5-flash",
        agent_model="models/gemini-3.5-flash-lite",
        judge_model="models/gemini-3.5-flash",
        embedding_model="models/gemini-embedding-001",
    )
    ctx["config.similarity_threshold"] = "0.74"
    ctx["config.holdout_frac"] = f"{cfg.holdout_frac:.2f}"
    ctx["config.min_evals_holdout"] = str(MIN_EVALS_FOR_HOLDOUT)
    ctx["config.max_llm_calls"] = str(cfg.max_llm_calls)
    ctx["config.max_tokens"] = f"{cfg.max_tokens:,}"
    ctx["config.max_wall_seconds"] = f"{int(cfg.max_wall_seconds)}s"
    ctx["config.rpm"] = str(cfg.rpm)
    ctx["config.concurrency"] = str(cfg.concurrency)
    ctx["config.max_optimizer_iters"] = str(HARD_MAX_ITERATIONS)
    ctx["config.generator_model"] = cfg.generator_model
    ctx["config.agent_model"] = cfg.agent_model
    ctx["config.judge_model"] = cfg.judge_model
    ctx["config.embedding_model"] = cfg.embedding_model

    # Verify split_eval_set is referenced & imported cleanly
    assert callable(split_eval_set)
    return ctx


def render_interview_notes(
    template_text: str,
    context: dict[str, str],
) -> str:
    """Substitute all `{{key}}` tags in `template_text`, failing on any unknown or leftover tag."""
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in context:
            missing.append(key)
            return match.group(0)
        return str(context[key])

    rendered = TAG_PATTERN.sub(_replace, template_text)
    if missing:
        unique_missing = sorted(set(missing))
        raise KeyError(f"Unknown template tag(s): {unique_missing}")
    leftover = TAG_PATTERN.findall(rendered)
    if leftover:
        raise ValueError(f"Unresolved template tag(s) remain after render: {sorted(set(leftover))}")
    return rendered


def extract_referenced_paths(markdown_text: str) -> list[str]:
    """Extract all repo file/directory paths referenced in code spans or markdown links."""
    found: set[str] = set()
    candidates: list[str] = []
    candidates.extend(re.findall(r"`([^`\n]+)`", markdown_text))
    candidates.extend(re.findall(r"\[[^\]]+\]\(([^)\s]+)\)", markdown_text))

    for raw in candidates:
        cleaned = raw.strip().split("#", 1)[0].strip()
        if not cleaned or " " in cleaned or "*" in cleaned or "<" in cleaned or ">" in cleaned:
            continue
        if cleaned.startswith(_REPO_PREFIXES) or cleaned in _ROOT_REPO_FILES:
            found.add(cleaned.rstrip("/"))
    return sorted(found)


def build_interview_notes_markdown(
    repo_root: Path = REPO_ROOT,
    template_path: Path | None = None,
    runs_root: Path | None = None,
) -> str:
    """Build full Markdown content for `docs/INTERVIEW_NOTES.md`."""
    tpl = template_path or (repo_root / "docs" / "INTERVIEW_NOTES.template.md")
    template_text = tpl.read_text(encoding="utf-8")
    context = collect_template_context(repo_root=repo_root, runs_root=runs_root)
    return render_interview_notes(template_text, context)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build docs/INTERVIEW_NOTES.md from template + artifacts.")
    parser.add_argument("--template", type=Path, default=REPO_ROOT / "docs" / "INTERVIEW_NOTES.template.md")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "INTERVIEW_NOTES.md")
    args = parser.parse_args()

    rendered = build_interview_notes_markdown(
        repo_root=REPO_ROOT,
        template_path=args.template,
        runs_root=args.runs_root,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"Wrote interview notes to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
