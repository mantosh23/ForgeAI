"""Phase 11 live test: completely unseen brief and corpus running unattended via CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeai.forge import main as forge_main
from scripts.build_demo_datasets import _build_multipage_pdf


@pytest.mark.live
def test_phase11_live_unseen_hydroponic_agronomy_unattended(tmp_path: Path) -> None:
    docs = tmp_path / "greenhouse_docs"
    docs.mkdir()
    (docs / "nutrient_schedule.csv").write_text(
        (
            "crop_code,crop_name,ec_target_ms,ph_min,ph_max,dose_ml_per_liter,reservoir_temp_c\n"
            "CRP-01,Butterhead Lettuce,1.4,5.6,6.0,3.5,19\n"
            "CRP-02,Genovese Basil,1.8,5.8,6.2,4.2,21\n"
            "CRP-03,Heirloom Cherry Tomato,2.6,5.5,6.1,6.0,20\n"
            "CRP-04,Albion Strawberry,1.6,5.4,5.9,3.8,18\n"
        ),
        encoding="utf-8",
    )
    (docs / "environmental_lighting.md").write_text(
        (
            "# Controlled Greenhouse Bay Schedules\n\n"
            "- Vegetative leafy bays maintain an **18-hour photoperiod** at **21 degrees Celsius** daytime and **17 degrees Celsius** night.\n"
            "- Fruiting vine bays run a **14-hour photoperiod** and vent humidity whenever vapor pressure deficit drops below **0.8 kPa**.\n"
            "- Ultrasonic fogging nozzles activate for **45 seconds every 15 minutes** when canopy humidity falls under 60%.\n"
        ),
        encoding="utf-8",
    )
    (docs / "biosecurity_protocol.pdf").write_bytes(
        _build_multipage_pdf(
            [
                [
                    "Conservatory Biosecurity & Hygiene Protocol - Page 1",
                    "- All propagation technicians must stand in quaternary ammonium footbaths for 90 seconds before Bay 3 entry.",
                    "- Airlock UV-C sterilization cycles run automatically for 12 minutes after sticky-trap pest detection.",
                    "- Nutrient mixing tanks are drained, flushed, and sanitized every 14 calendar days.",
                ]
            ]
        )
    )

    brief = (
        "I need an unattended assistant for greenhouse agronomy technicians so they can quickly check crop nutrient targets "
        "and pH windows from our schedule, calculate total nutrient concentrate volumes for tank refills, verify bay lighting "
        "photoperiods and biosecurity airlock timings, and answer municipal water utility zoning permit fees."
    )
    runs_dir = tmp_path / "runs"
    rc = forge_main(
        [
            "--brief",
            brief,
            "--docs",
            str(docs),
            "--run-name",
            "live-p11-unseen",
            "--auto",
            "--max-iter",
            "2",
            "--no-cache",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc == 0

    run_dir = runs_dir / "live-p11-unseen"
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    agent_yaml = (run_dir / "agent_final.yaml").read_text(encoding="utf-8")
    report_text = (run_dir / "report.md").read_text(encoding="utf-8")

    assert meta["final_score"] >= 0.85
    assert "- csv_lookup" in agent_yaml
    assert "- calculator" in agent_yaml
    assert "- weather" not in agent_yaml
    assert "## 10. Caveats" in report_text
