"""Artifact completeness, secret-leak, and repo portability verifier."""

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

from forgeai.events import ForgeEvent
from forgeai.schemas import AgentDefinition

EXPECTED_EVIDENCE_RUNS: tuple[str, ...] = (
    "demo_run_1",
    "demo_run_2",
    "unseen_run_u1",
    "unseen_run_u2",
    "unseen_run_u3",
)

REQUIRED_RUN_FILES: tuple[str, ...] = (
    "requirements.json",
    "groundability.json",
    "agent_v0.yaml",
    "agent_final.yaml",
    "evals.json",
    "evalgen_drop_log.json",
    "iteration_log.json",
    "optimizer_summary.json",
    "holdout_results.json",
    "baselines.json",
    "events.jsonl",
    "scorecard.md",
    "report.md",
    "run_meta.json",
    "generation_audit.json",
    "checkpoint.json",
)

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".forgeai_cache",
}
_SKIP_FILES = {".env", ".DS_Store"}

# Build forbidden byte sequences dynamically so this script never triggers on itself.
_FORBIDDEN_BYTE_MARKERS: tuple[tuple[str, bytes], ...] = (
    ("absolute user-root path", b"/Us" + b"ers/"),
    ("absolute home-dir path", b"/ho" + b"me/"),
    ("Windows profile path", b"C:\\Us" + b"ers\\"),
    ("local URI scheme", b"fi" + b"le:" + b"//"),
    ("local user identifier", b"man" + b"tosh"),
)

_SECRET_BYTE_REGEXES: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    ("Google API key pattern", re.compile((b"AI" + b"za") + rb"[0-9A-Za-z_-]{20,}")),
    ("Google OAuth token pattern", re.compile(rb"\b" + (b"AQ" + rb"\.") + rb"[0-9A-Za-z_-]{15,}")),
    ("OpenAI API key pattern", re.compile(rb"(?<![A-Za-z0-9_-])" + (b"sk-") + rb"(?:proj-|svcacct-)?[0-9A-Za-z_-]{16,}")),
    (
        "Key assignment secret pattern",
        re.compile(
            rb"(?:GOOGLE_API_KEY|GEMINI_API_KEY|OPENAI_API_KEY|API_KEY|SECRET_KEY)\s*[:=]\s*['\"]?(?!your-(?:google|openai)-api-key-here\b)[A-Za-z0-9_.-]{20,}"
        ),
    ),
)

_REPO_SCAN_TARGETS: tuple[str, ...] = (
    "README.md",
    "PROGRESS.md",
    "DEV_LOG.md",
    "app.py",
    "forge.py",
    "runner.py",
    "requirements.txt",
    "docs",
    "examples",
    "forgeai",
    "scripts",
    "tests/fixtures",
    "tests/unit",
    "tests/live",
)


def scan_file_bytes(path: Path, *, root: Path = REPO_ROOT) -> list[str]:
    """Scan any text or binary file's raw bytes for forbidden local paths, usernames, or secrets."""
    violations: list[str] = []
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [f"{path}: unable to read bytes ({exc})"]

    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    low = raw.lower()
    for label, marker in _FORBIDDEN_BYTE_MARKERS:
        if marker.lower() in low:
            violations.append(f"{rel}: contains forbidden {label}")
    for label, regex in _SECRET_BYTE_REGEXES:
        if regex.search(raw):
            violations.append(f"{rel}: matches forbidden {label}")
    return violations


def scan_directory_bytes(directory: Path, *, root: Path = REPO_ROOT) -> list[str]:
    """Recursively scan all files (including binary files) inside `directory`."""
    violations: list[str] = []
    if not directory.exists():
        return violations
    if directory.is_file():
        return scan_file_bytes(directory, root=root)
    for item in sorted(directory.rglob("*")):
        if not item.is_file():
            continue
        if any(part in _SKIP_DIRS for part in item.parts) or item.name in _SKIP_FILES:
            continue
        violations.extend(scan_file_bytes(item, root=root))
    return violations


def verify_repo_portability(
    repo_root: Path = REPO_ROOT, *, include_runs: bool = False
) -> list[str]:
    """Scan repository docs, code, scripts, fixtures, and optionally runs for path/secret leaks."""
    violations: list[str] = []
    targets = list(_REPO_SCAN_TARGETS) + (["runs"] if include_runs else [])
    for rel_target in targets:
        target = repo_root / rel_target
        if target.exists():
            violations.extend(scan_directory_bytes(target, root=repo_root))
    return violations


def _extract_section(markdown: str, heading_prefix: str) -> str:
    pattern = re.compile(
        rf"^##\s+{re.escape(heading_prefix)}.*?(?=^##\s+|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    m = pattern.search(markdown)
    return m.group(0) if m else ""


def verify_run_dir(run_dir: Path | str, *, repo_root: Path = REPO_ROOT) -> list[str]:
    """Strictly verify completeness, report consistency, events, evals, and portability of one run."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        return [f"{rdir}: run directory does not exist."]

    errors: list[str] = []
    prefix = rdir.name

    # 1. Portability + binary/text secret scan inside run_dir
    errors.extend(scan_directory_bytes(rdir, root=repo_root))

    # 2. Required artifacts exist
    for fname in REQUIRED_RUN_FILES:
        if not (rdir / fname).is_file():
            errors.append(f"[{prefix}] missing required file: {fname}")

    if any(f"missing required file" in e for e in errors):
        return errors

    # 3. Parse core JSON/YAML/MD artifacts
    try:
        meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
        ground = json.loads((rdir / "groundability.json").read_text(encoding="utf-8"))
        gen_audit = json.loads((rdir / "generation_audit.json").read_text(encoding="utf-8"))
        evals = json.loads((rdir / "evals.json").read_text(encoding="utf-8"))
        drop_log = json.loads((rdir / "evalgen_drop_log.json").read_text(encoding="utf-8"))
        iter_logs = json.loads((rdir / "iteration_log.json").read_text(encoding="utf-8"))
        holdout = json.loads((rdir / "holdout_results.json").read_text(encoding="utf-8"))
        eval_split = (
            json.loads((rdir / "eval_split.json").read_text(encoding="utf-8"))
            if (rdir / "eval_split.json").is_file()
            else None
        )
        AgentDefinition.from_yaml((rdir / "agent_v0.yaml").read_text(encoding="utf-8"))
        AgentDefinition.from_yaml((rdir / "agent_final.yaml").read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"[{prefix}] corrupted JSON or YAML artifact: {exc}")
        return errors

    report_md = (rdir / "report.md").read_text(encoding="utf-8")

    # 4. Iteration logs & results_iter_<N>.json completeness
    if not isinstance(iter_logs, list):
        errors.append(f"[{prefix}] iteration_log.json must be a JSON list.")
        iter_logs = []
    if len(iter_logs) > 3:
        errors.append(f"[{prefix}] iteration count exceeds cap (3): {len(iter_logs)}")

    if int(meta.get("artifact_version", 1) or 1) < 2:
        errors.append(
            f"[{prefix}] run_meta.json has artifact_version < 2 (legacy v1 runs are no longer accepted)."
        )

    opt_sum_path = rdir / "optimizer_summary.json"
    if not opt_sum_path.is_file():
        errors.append(f"[{prefix}] missing required file: optimizer_summary.json")
    else:
        try:
            opt_sum = json.loads(opt_sum_path.read_text(encoding="utf-8"))
            if not isinstance(opt_sum, dict) or "rejected_patch_memory" not in opt_sum:
                errors.append(f"[{prefix}] optimizer_summary.json missing 'rejected_patch_memory'.")
            if not str(opt_sum.get("stop_reason") or "").strip():
                errors.append(f"[{prefix}] optimizer_summary.json missing 'stop_reason'.")
        except Exception as exc:
            errors.append(f"[{prefix}] corrupted optimizer_summary.json: {exc}")

    for idx, entry in enumerate(iter_logs, start=1):
        if not isinstance(entry, dict):
            errors.append(f"[{prefix}] iteration_log[{idx}] is not a dict.")
            continue
        if not str(entry.get("reason") or "").strip():
            errors.append(f"[{prefix}] iteration {idx} missing non-empty reason.")
        chg = entry.get("change")
        if not isinstance(chg, dict) or not all(
            str(chg.get(k) or "").strip() for k in ("type", "target", "diff")
        ):
            errors.append(f"[{prefix}] iteration {idx} change missing type/target/diff.")
        if not isinstance(entry.get("rolled_back"), bool):
            errors.append(f"[{prefix}] iteration {idx} missing boolean rolled_back flag.")
        if entry.get("rolled_back") and "rolled back" not in str(entry.get("reason", "")).lower():
            errors.append(f"[{prefix}] iteration {idx} flagged rolled_back without explanation.")

    expected_iters = list(range(len(iter_logs) + 1))
    last_dev_results: list[dict[str, Any]] = []
    for it_num in expected_iters:
        res_file = rdir / f"results_iter_{it_num}.json"
        if not res_file.is_file():
            errors.append(f"[{prefix}] missing results file for iteration {it_num}: {res_file.name}")
        else:
            parsed_res = json.loads(res_file.read_text(encoding="utf-8"))
            if it_num == len(iter_logs):
                last_dev_results = parsed_res

    # 5. Report structural checks & Section 6 failing-case parity
    if "dev vs holdout" not in report_md.lower():
        errors.append(f"[{prefix}] report.md missing Dev vs Holdout section.")

    sec6 = _extract_section(report_md, "6.")
    if not sec6:
        errors.append(f"[{prefix}] report.md missing Section 6 (What Still Fails and Why).")
    else:
        accepted_final_it = max(
            [0]
            + [
                int(e["iteration"])
                for e in iter_logs
                if isinstance(e, dict) and not e.get("rolled_back") and "iteration" in e
            ]
        )
        accepted_res_file = rdir / f"results_iter_{accepted_final_it}.json"
        accepted_results = (
            json.loads(accepted_res_file.read_text(encoding="utf-8"))
            if accepted_res_file.is_file()
            else last_dev_results
        )
        dev_fails = [
            str(r["case_id"])
            for r in accepted_results
            if isinstance(r, dict) and r.get("failure_category")
        ]
        dev_sec6 = sec6.split("**Held-Out Set Failures")[0]
        if dev_fails:
            for cid in dev_fails:
                if cid not in dev_sec6:
                    errors.append(
                        f"[{prefix}] report Section 6 missing failing dev case_id '{cid}'."
                    )
        else:
            if "None" not in dev_sec6:
                errors.append(
                    f"[{prefix}] report Section 6 should explicitly state None for 0 dev failures."
                )

    sec10 = _extract_section(report_md, "10.")
    if not sec10 or len(sec10.strip().splitlines()) < 3:
        errors.append(f"[{prefix}] report.md missing Section 10 Caveats or caveats empty.")

    # 6. Holdout bucket coverage check
    no_holdout = bool(eval_split and (eval_split.get("no_holdout") or eval_split.get("tiny_fallback")))
    if no_holdout:
        if "warning" not in report_md.lower() and not (eval_split or {}).get("warnings"):
            errors.append(f"[{prefix}] tiny/no-holdout active without explicit warning.")
    else:
        bucket_counts: dict[str, int] = {}
        for ec in evals:
            cat = str(ec.get("category", ""))
            bucket_counts[cat] = bucket_counts.get(cat, 0) + 1
        holdout_buckets = holdout.get("final_bucket_scores") or {}
        for cat, total_cnt in bucket_counts.items():
            if total_cnt >= 3:
                hb = holdout_buckets.get(cat) or {}
                if int(hb.get("count", 0)) < 1:
                    errors.append(
                        f"[{prefix}] holdout missing bucket '{cat}' despite {total_cnt} total cases."
                    )

    # 7. events.jsonl validity
    ev_lines = [ln for ln in (rdir / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not ev_lines:
        errors.append(f"[{prefix}] events.jsonl is empty.")
    else:
        parsed_events: list[ForgeEvent] = []
        for lno, ln in enumerate(ev_lines, start=1):
            try:
                parsed_events.append(ForgeEvent.model_validate_json(ln))
            except Exception as exc:
                errors.append(f"[{prefix}] events.jsonl invalid JSON at line {lno}: {exc}")
        if parsed_events:
            if parsed_events[0].event_type != "stage_started":
                errors.append(
                    f"[{prefix}] events.jsonl must start with stage_started, got {parsed_events[0].event_type}."
                )
            if parsed_events[-1].event_type != "run_finished":
                errors.append(
                    f"[{prefix}] events.jsonl must end with run_finished, got {parsed_events[-1].event_type}."
                )

        # 7b. Human checkpoint (--approve) evidence check
        if bool(meta.get("approve", False)):
            if not any(ev.event_type == "requirements_approved" for ev in parsed_events):
                errors.append(
                    f"[{prefix}] approve=true run missing 'requirements_approved' event in events.jsonl."
                )
            try:
                req_obj = json.loads((rdir / "requirements.json").read_text(encoding="utf-8"))
            except Exception:
                req_obj = {}
            app_obj = req_obj.get("approval") if isinstance(req_obj, dict) else None
            if not isinstance(app_obj, dict) or app_obj.get("approved") is not True:
                errors.append(
                    f"[{prefix}] approve=true run missing valid 'approval' object in requirements.json."
                )
            elif app_obj.get("mode") not in {"cli", "ui"} or not isinstance(app_obj.get("edited"), bool):
                errors.append(
                    f"[{prefix}] requirements.json approval object missing valid mode/edited fields."
                )

    # 8. Tool attachments + groundability audit
    selected_tools = gen_audit.get("selected_tools") or []
    tool_reasons = gen_audit.get("tool_reasons") or {}
    for tname in selected_tools:
        if not str(tool_reasons.get(tname) or "").strip():
            errors.append(f"[{prefix}] attached tool '{tname}' missing rationale in generation_audit.json.")
    if "topics" not in ground or not isinstance(ground.get("topics"), list):
        errors.append(f"[{prefix}] groundability.json missing 'topics' list.")

    # 9. Eval kept counts & bucket minimums (or explicit warning)
    total_kept = int(drop_log.get("total_kept", len(evals)))
    meta_warns = " ".join(str(w) for w in meta.get("warnings", []))
    report_low = report_md.lower()
    if (
        total_kept < 20
        and "shortfall" not in meta_warns.lower()
        and "shortfall" not in report_low
        and "fewer" not in report_low
    ):
        errors.append(f"[{prefix}] kept evals {total_kept} < 20 without recorded warning.")

    bucket_mins = {"answerable": 10, "out_of_scope": 5, "edge": 4}
    actual_buckets: dict[str, int] = {}
    for ec in evals:
        cat = str(ec.get("category", ""))
        actual_buckets[cat] = actual_buckets.get(cat, 0) + 1
    for cat, minimum in bucket_mins.items():
        if actual_buckets.get(cat, 0) < minimum:
            if (
                "shortfall" not in meta_warns.lower()
                and "shortfall" not in report_low
                and "minimum" not in report_low
            ):
                errors.append(
                    f"[{prefix}] bucket '{cat}' count {actual_buckets.get(cat, 0)} < {minimum} without warning."
                )

    # 10. run_meta usage/budget/redaction check
    cfg = meta.get("config") or {}
    if cfg.get("google_api_key") not in {"", "***", None}:
        errors.append(f"[{prefix}] run_meta.json config.google_api_key not redacted.")
    if cfg.get("openai_api_key") not in {"", "***", None}:
        errors.append(f"[{prefix}] run_meta.json config.openai_api_key not redacted.")
    usage = meta.get("usage") or {}
    for field in ("llm_calls", "embedding_calls", "cache_hits"):
        if field not in usage:
            errors.append(f"[{prefix}] run_meta.json usage missing '{field}'.")
    if "wall_clock_seconds" not in meta:
        errors.append(f"[{prefix}] run_meta.json missing 'wall_clock_seconds'.")

    # 11. Degraded-start disclosure & Baseline Discrimination parity (Phase 21)
    if bool(meta.get("degraded_start", False)):
        if "degraded-start" not in report_low and "degraded_start" not in report_low:
            errors.append(
                f"[{prefix}] degraded_start=true run missing prominent DEGRADED-START disclosure in report.md."
            )

    bl_path = rdir / "baselines.json"
    if not bl_path.is_file():
        errors.append(f"[{prefix}] missing required file: baselines.json.")
    else:
        sec11 = _extract_section(report_md, "11.")
        if not sec11 or "discrimination" not in sec11.lower():
            errors.append(
                f"[{prefix}] report.md missing Section 11 Eval Difficulty & Baseline Discrimination."
            )
        else:
            try:
                bl_obj = json.loads(bl_path.read_text(encoding="utf-8"))
                for split_key in ("dev", "holdout"):
                    sp = bl_obj.get(split_key)
                    if isinstance(sp, dict):
                        gap_str = f"{float(sp['discrimination_gap']):+.4f}"
                        best_str = f"{float(sp['best_baseline_score']):.4f}"
                        if gap_str not in sec11 or best_str not in sec11:
                            errors.append(
                                f"[{prefix}] report Section 11 numbers mismatch baselines.json ({split_key}: expected {gap_str}/{best_str})."
                            )
                        if sp.get("low_discrimination_warning") and "warning" not in sec11.lower():
                            errors.append(
                                f"[{prefix}] report Section 11 missing low-discrimination warning for {split_key}."
                            )
            except Exception as exc:
                errors.append(f"[{prefix}] corrupted baselines.json: {exc}")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify ForgeAI runs and repo portability.")
    parser.add_argument("--run-dir", default=None, help="Verify one specific run directory.")
    parser.add_argument("--runs-root", default="runs", help="Root runs directory (default: runs).")
    parser.add_argument("--repo-only", action="store_true", help="Only run whole-repo portability/secret scan.")
    parser.add_argument(
        "--require-all-five",
        action="store_true",
        help="Require all 5 canonical evidence runs to exist under --runs-root.",
    )
    args = parser.parse_args(argv)

    all_errors = verify_repo_portability(REPO_ROOT, include_runs=False)
    if args.repo_only:
        if all_errors:
            print("FAIL:\n" + "\n".join(all_errors), file=sys.stderr)
            return 1
        print("OK: repo portability and secret scan passed.")
        return 0

    if args.run_dir:
        all_errors.extend(verify_run_dir(Path(args.run_dir), repo_root=REPO_ROOT))
    else:
        runs_root = Path(args.runs_root)
        run_dirs = sorted(
            p for p in runs_root.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
        if args.require_all_five:
            found_names = {p.name for p in run_dirs}
            for expected in EXPECTED_EVIDENCE_RUNS:
                if expected not in found_names:
                    all_errors.append(f"Missing expected committed evidence run: {expected}")
        for rdir in run_dirs:
            all_errors.extend(verify_run_dir(rdir, repo_root=REPO_ROOT))

    if all_errors:
        print("FAIL:\n" + "\n".join(all_errors), file=sys.stderr)
        return 1
    print("OK: all artifact and portability checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
