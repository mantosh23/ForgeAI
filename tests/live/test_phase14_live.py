"""Phase 14 live smoke test: Demo 2 docs end-to-end with stratified holdout evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeai.forge import main as forge_main


@pytest.mark.live
def test_phase14_live_demo2_with_holdout(tmp_path: Path) -> None:
    demo2_dir = Path("examples/demo_2_maritime_ops")
    if not (demo2_dir / "docs").is_dir():
        pytest.skip("examples/demo_2_maritime_ops not found.")

    runs_dir = tmp_path / "runs"
    rc = forge_main(
        [
            "--brief",
            f"@{demo2_dir / 'brief.txt'}",
            "--docs",
            str(demo2_dir / "docs"),
            "--run-name",
            "live-p14-demo2",
            "--auto",
            "--max-iter",
            "2",
            "--holdout-frac",
            "0.25",
            "--no-cache",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc == 0

    run_dir = runs_dir / "live-p14-demo2"
    assert (run_dir / "eval_split.json").is_file()
    assert (run_dir / "holdout_results.json").is_file()
    split = json.loads((run_dir / "eval_split.json").read_text(encoding="utf-8"))
    holdout = json.loads((run_dir / "holdout_results.json").read_text(encoding="utf-8"))
    assert len(split["holdout_ids"]) >= 3
    assert len(split["dev_ids"]) >= 10
    assert "final_overall_score" in holdout
    report_txt = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "Dev vs Holdout" in report_txt
    assert "## 10. Caveats" in report_txt
    print(
        f"\n[LIVE PHASE 14] dev_count={len(split['dev_ids'])} holdout_count={len(split['holdout_ids'])} "
        f"dev_v0={holdout['dev_v0_score']:.4f} dev_final={holdout['dev_final_score']:.4f} "
        f"holdout_v0={holdout['v0_overall_score']:.4f} holdout_final={holdout['final_overall_score']:.4f} "
        f"gap={holdout['dev_holdout_gap']:+.4f}"
    )
