"""ForgeAI CLI entrypoint (`forge.py` / `python -m forgeai.forge`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from forgeai.compare import compare_agents, compare_run_versions
from forgeai.config import ConfigurationError, ForgeConfig
from forgeai.export import export_agent_bundle
from forgeai.graph import run_factory
from forgeai.llm import redact_secrets
from forgeai.rag import build_inventory
from forgeai.runner import load_agent_definition
from forgeai.schemas import EvalCase


def _resolve_brief(brief_arg: str) -> str:
    """Resolve `--brief` text, or read file contents if passed `@path` or an existing file."""
    raw = brief_arg.strip()
    if raw.startswith("@") and len(raw) > 1:
        p = Path(raw[1:])
        if not p.is_file():
            raise FileNotFoundError(f"Brief file not found: {p}")
        return p.read_text(encoding="utf-8").strip()
    p = Path(raw)
    if len(raw) < 256 and p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forge.py",
        description="ForgeAI: Build, evaluate, optimize, and report grounded RAG agents from brief + documents.",
    )
    parser.add_argument(
        "--brief",
        default=None,
        help="Natural-language requirements brief (or @path / file path).",
    )
    parser.add_argument(
        "--docs",
        default=None,
        help="Directory containing corpus documents (.pdf, .txt, .md, .csv).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run identifier under runs_dir (defaults to timestamped slug).",
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Root directory for persisted run artifacts (default: runs).",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Run unattended without prompting interactively for clarifications.",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Interactive checkpoint prompting user to review/approve generated Requirements.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=3,
        help="Maximum optimizer iterations (hard-capped at 3; 0 skips optimization).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from `<runs-dir>/<run-name>/checkpoint.json`.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the deterministic disk LLM/embedding cache.",
    )
    parser.add_argument(
        "--max-calls",
        "--max-llm-calls",
        dest="max_calls",
        type=int,
        default=None,
        help="Override maximum cumulative LLM calls budget.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override maximum cumulative tokens budget.",
    )
    parser.add_argument(
        "--max-seconds",
        "--max-wall-seconds",
        dest="max_seconds",
        type=float,
        default=None,
        help="Override maximum wall-clock seconds budget.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments, config defaults, and document inventory without making LLM calls.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run blind pairwise A/B comparison across `--run-dir` (`v0` vs `final`) or `--agent-a`/`--agent-b`.",
    )
    parser.add_argument(
        "--export",
        dest="export_dir",
        default=None,
        help="Export a standalone agent bundle (agent.yaml, docs/, faiss_index/, ask.py, AGENT_CARD.md).",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Existing run directory for `--compare` or `--export`.",
    )
    parser.add_argument("--agent", default=None, help="Agent YAML path for `--export`.")
    parser.add_argument("--agent-a", default=None, help="First agent YAML path for `--compare`.")
    parser.add_argument("--agent-b", default=None, help="Second agent YAML path for `--compare`.")
    parser.add_argument("--evals", default=None, help="Eval cases JSON path for `--compare`.")
    parser.add_argument("--out-dir", default=None, help="Output directory for `--compare` report.")
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional cap on number of eval cases to compare in `--compare` mode.",
    )
    parser.add_argument(
        "--holdout-frac",
        type=float,
        default=None,
        help="Fraction of validated eval cases reserved for held-out scoring (0.0-0.5, default from config 0.25).",
    )
    parser.add_argument(
        "--no-holdout",
        action="store_true",
        help="Disable held-out eval split and use all eval cases in dev (emits warning in report).",
    )
    parser.add_argument(
        "--repeat-eval",
        type=int,
        default=None,
        help="Re-score the final agent N times (cache bypassed) to measure run-to-run score variance (default 1).",
    )
    parser.add_argument(
        "--baselines",
        action="store_true",
        help="Evaluate deliberately weak baselines on `--run-dir` (or inline during a run) and report discrimination gaps.",
    )
    parser.add_argument(
        "--baselines-threshold",
        type=float,
        default=None,
        help="Minimum discrimination gap before low-discrimination warning fires (default 0.20).",
    )
    parser.add_argument(
        "--hard-evals",
        action="store_true",
        help="Opt-in harder eval tier (~5 extra multi-hop, numeric, conditional, or negation cases with subtype='hard').",
    )
    parser.add_argument(
        "--degrade-start",
        action="store_true",
        help="Artificially weaken generated agent_v0 (top_k=1, smaller overlap, vague grounding/refusal) to demonstrate optimizer recovery.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable one-line live CLI progress output (events.jsonl is still written).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_iter < 0:
        print("Error: --max-iter must be >= 0.", file=sys.stderr)
        return 2
    if args.holdout_frac is not None and not (0.0 <= args.holdout_frac <= 0.5):
        print("Error: --holdout-frac must be between 0.0 and 0.5.", file=sys.stderr)
        return 2
    if args.repeat_eval is not None and not (1 <= args.repeat_eval <= 20):
        print("Error: --repeat-eval must be between 1 and 20.", file=sys.stderr)
        return 2

    if args.export_dir:
        try:
            bundle = export_agent_bundle(
                agent_path=args.agent,
                docs_dir=args.docs,
                run_dir=args.run_dir,
                out_dir=args.export_dir,
            )
            print(f"Exported portable agent bundle to: {bundle.bundle_dir}")
            print(f"Agent card: {bundle.card_path}")
            return 0
        except Exception as exc:
            print(f"Export failed: {redact_secrets(str(exc))}", file=sys.stderr)
            return 1

    if args.compare:
        overrides_cmp: dict[str, Any] = {"bypass_cache": bool(args.no_cache)}
        if args.max_calls is not None:
            overrides_cmp["max_llm_calls"] = args.max_calls
        try:
            cfg_cmp = ForgeConfig.from_env(require_api_key=True, **overrides_cmp)
            if args.run_dir:
                rep = compare_run_versions(
                    run_dir=args.run_dir,
                    config=cfg_cmp,
                    out_dir=args.out_dir,
                    max_cases=args.max_cases,
                )
            else:
                if not (args.agent_a and args.agent_b and args.evals and args.docs):
                    parser.error(
                        "--compare requires either --run-dir OR all of --agent-a, --agent-b, --evals, --docs."
                    )
                from forgeai.llm import LLMClient

                ev_list = [
                    EvalCase.model_validate(item)
                    for item in json.loads(Path(args.evals).read_text(encoding="utf-8"))
                ]
                rep = compare_agents(
                    agent_a=load_agent_definition(args.agent_a),
                    agent_b=load_agent_definition(args.agent_b),
                    evals=ev_list,
                    docs_dir=args.docs,
                    llm_client=LLMClient(config=cfg_cmp),
                    config=cfg_cmp,
                    out_dir=args.out_dir,
                    max_cases=args.max_cases,
                )
            print(
                f"Comparison complete ({rep.total_compared} cases): "
                f"A({rep.agent_a_version}) wins={rep.a_wins}, "
                f"B({rep.agent_b_version}) wins={rep.b_wins}, ties={rep.ties}, "
                f"swap_agreement={rep.swap_agreement_rate:.2f}"
            )
            return 0
        except Exception as exc:
            print(f"Comparison failed: {redact_secrets(str(exc))}", file=sys.stderr)
            return 1

    if args.baselines and args.run_dir and not (args.brief and args.docs):
        overrides_bl: dict[str, Any] = {"bypass_cache": bool(args.no_cache)}
        if args.max_calls is not None:
            overrides_bl["max_llm_calls"] = args.max_calls
        if args.baselines_threshold is not None:
            overrides_bl["baseline_discrimination_threshold"] = args.baselines_threshold
        try:
            repo_root_path = str(Path(__file__).resolve().parents[1])
            if repo_root_path not in sys.path:
                sys.path.insert(0, repo_root_path)
            from scripts.baseline_discrimination import evaluate_run_baselines

            cfg_bl = ForgeConfig.from_env(require_api_key=True, **overrides_bl)
            bl_sum = evaluate_run_baselines(
                args.run_dir,
                config=cfg_bl,
                threshold=args.baselines_threshold,
                write_outputs=True,
            )
            parts = []
            if bl_sum.dev is not None:
                parts.append(
                    f"dev={bl_sum.dev.final_agent_score:.4f} vs {bl_sum.dev.best_baseline_name}({bl_sum.dev.best_baseline_score:.4f}) gap={bl_sum.dev.discrimination_gap:+.4f}"
                )
            if bl_sum.holdout is not None:
                parts.append(
                    f"holdout={bl_sum.holdout.final_agent_score:.4f} vs {bl_sum.holdout.best_baseline_name}({bl_sum.holdout.best_baseline_score:.4f}) gap={bl_sum.holdout.discrimination_gap:+.4f}"
                )
            print(f"Baselines complete (calls={bl_sum.llm_calls}): " + " | ".join(parts))
            return 0
        except Exception as exc:
            print(f"Baseline discrimination failed: {redact_secrets(str(exc))}", file=sys.stderr)
            return 1

    if not args.resume and (not args.brief or not args.docs):
        parser.error("--brief and --docs are required unless --resume is specified.")
    if args.resume and not args.run_name:
        parser.error("--run-name is required when using --resume.")

    overrides: dict[str, Any] = {
        "runs_dir": Path(args.runs_dir),
        "bypass_cache": bool(args.no_cache),
    }
    if args.max_calls is not None:
        overrides["max_llm_calls"] = args.max_calls
    if args.max_tokens is not None:
        overrides["max_tokens"] = args.max_tokens
    if args.max_seconds is not None:
        overrides["max_wall_seconds"] = args.max_seconds
    if args.holdout_frac is not None:
        overrides["holdout_frac"] = args.holdout_frac
    if args.no_holdout:
        overrides["no_holdout"] = True
    if args.repeat_eval is not None:
        overrides["repeat_eval"] = args.repeat_eval

    try:
        config = ForgeConfig.from_env(
            require_api_key=not args.dry_run,
            **overrides,
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    if args.dry_run:
        docs_dir = Path(args.docs)
        if not docs_dir.is_dir():
            print(f"Error: docs directory not found: {docs_dir}", file=sys.stderr)
            return 2
        try:
            brief_text = _resolve_brief(args.brief)
        except Exception as exc:
            print(f"Error reading brief: {redact_secrets(str(exc))}", file=sys.stderr)
            return 2
        inventory = build_inventory(docs_dir)
        print("ForgeAI Dry-Run Execution Plan")
        print(f"- Brief chars: {len(brief_text)}")
        print(f"- Docs dir: {docs_dir.resolve()} ({inventory.total_files} files, {inventory.total_chars} chars)")
        print(f"- Files: {[f.filename for f in inventory.files]}")
        if inventory.warnings:
            print(f"- Inventory warnings: {inventory.warnings}")
        print(
            f"- Models: generator={config.generator_model}, agent={config.agent_model}, "
            f"judge={config.judge_model}, embedding={config.embedding_model}"
        )
        print(
            f"- Budget caps: max_llm_calls={config.max_llm_calls}, max_tokens={config.max_tokens}, "
            f"max_wall_seconds={config.max_wall_seconds}"
        )
        print(
            f"- Modes: auto={args.auto}, approve={args.approve}, max_iter={min(args.max_iter, 3)}, "
            f"no_cache={args.no_cache}, hard_evals={args.hard_evals}, "
            f"degrade_start={args.degrade_start}, baselines={args.baselines}"
        )
        print(
            f"- Split & Repeat: holdout_frac={config.holdout_frac}, "
            f"no_holdout={config.no_holdout}, repeat_eval={config.repeat_eval}"
        )
        return 0

    try:
        brief_text = _resolve_brief(args.brief) if args.brief else ""
        result = run_factory(
            brief=brief_text,
            docs_dir=args.docs or "",
            run_name=args.run_name,
            auto=args.auto,
            approve=args.approve,
            max_iter=args.max_iter,
            resume=args.resume,
            no_cache=args.no_cache,
            holdout_frac=config.holdout_frac,
            no_holdout=config.no_holdout,
            repeat_eval=config.repeat_eval,
            hard_evals=bool(args.hard_evals),
            degrade_start=bool(args.degrade_start),
            include_baselines=bool(args.baselines),
            baselines_threshold=args.baselines_threshold,
            print_progress=not args.no_progress,
            config=config,
        )
    except Exception as exc:
        print(f"ForgeAI run failed: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    print(
        f"ForgeAI run '{result.run_id}' complete: score={result.final_summary.overall_score:.4f}, "
        f"pass_rate={result.final_summary.pass_rate:.4f}, stop_reason={result.stop_reason}"
    )
    print(f"Report written to: {result.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
