"""Phase 8 live smoke test: unattended --auto end-to-end run on a 3-document fixture set."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.forge import main as forge_main


@pytest.mark.live
def test_phase8_live_unattended_auto_three_docs(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    docs_dir = tmp_path / "three_docs"
    docs_dir.mkdir()
    for fname in ("sample_guide.txt", "sample_notes.md", "catalog_sample.csv"):
        shutil.copy(fixtures_dir / fname, docs_dir / fname)

    runs_dir = tmp_path / "runs"
    rc = forge_main(
        [
            "--brief",
            (
                "Build a grounded assistant for observatory operators covering telescope "
                "booking rules, dome maintenance and optical alignment, catalog equipment "
                "lookup/prices, and cafeteria meal plans."
            ),
            "--docs",
            str(docs_dir),
            "--run-name",
            "live-phase8",
            "--auto",
            "--max-iter",
            "2",
            "--no-cache",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc == 0

    run_dir = runs_dir / "live-phase8"
    for fname in (
        "requirements.json",
        "groundability.json",
        "agent_v0.yaml",
        "agent_final.yaml",
        "evals.json",
        "evalgen_drop_log.json",
        "results_iter_0.json",
        "iteration_log.json",
        "scorecard.md",
        "report.md",
        "run_meta.json",
    ):
        assert (run_dir / fname).is_file(), f"Missing live artifact: {fname}"

    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "## 10. Caveats" in report_text
    assert "cafeteria" in report_text.lower()
