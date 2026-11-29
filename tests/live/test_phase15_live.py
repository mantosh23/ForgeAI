"""Phase 15 live profiling and unseen-domain unattended rehearsals (Demo 2 profile + U1, U2, U3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from forgeai.config import ForgeConfig
from forgeai.events import ForgeEvent
from forgeai.forge import main as forge_main
from forgeai.graph import run_factory
from forgeai.schemas import AgentDefinition

REPO_ROOT = Path(__file__).resolve().parents[2]


def _print_run_summary(label: str, run_dir: Path) -> dict[str, Any]:
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    ground = json.loads((run_dir / "groundability.json").read_text(encoding="utf-8"))
    split = json.loads((run_dir / "eval_split.json").read_text(encoding="utf-8"))
    holdout = json.loads((run_dir / "holdout_results.json").read_text(encoding="utf-8"))
    iter_log = json.loads((run_dir / "iteration_log.json").read_text(encoding="utf-8"))
    gen_audit = json.loads((run_dir / "generation_audit.json").read_text(encoding="utf-8"))
    req = json.loads((run_dir / "requirements.json").read_text(encoding="utf-8"))
    events = [
        ForgeEvent.model_validate_json(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    warn_events = [e.summary for e in events if e.event_type == "warning"]
    ungrounded = [t["topic"] for t in ground.get("topics", []) if t.get("status") == "ungrounded"]
    dev_traj = [holdout["dev_v0_score"]]
    for entry in iter_log:
        dev_traj.append(entry["score_after"])

    print(f"\n=== [{label}] ===")
    print(
        f"wall={meta['wall_clock_seconds']}s | calls={meta['usage']['llm_calls']} "
        f"| emb_calls={meta['usage']['embedding_calls']} | tokens={meta['usage']['total_tokens']}"
    )
    print(
        f"dev_count={len(split['dev_ids'])} holdout_count={len(split['holdout_ids'])} "
        f"| dev_traj={dev_traj} | holdout={holdout['v0_overall_score']}->{holdout['final_overall_score']} "
        f"| gap={holdout['dev_holdout_gap']:+.4f}"
    )
    selected_tools = gen_audit.get("selected_tools", gen_audit.get("tools", []))
    final_agent_path = run_dir / "agent_final.yaml"
    final_tools = (
        AgentDefinition.from_yaml(final_agent_path.read_text(encoding="utf-8")).tools
        if final_agent_path.is_file()
        else selected_tools
    )
    print(
        f"tools_selected={selected_tools} final_agent_tools={final_tools} | ungrounded={ungrounded}"
    )
    print(f"stop_reason={meta['stop_reason']} | warnings={len(warn_events)} {warn_events}")
    print("stage_profile:", json.dumps(meta.get("stage_profile", []), indent=2))
    print("call_profile:", json.dumps(meta.get("call_profile", {}), indent=2))
    print("must_refuse:", req.get("must_refuse", []))
    return meta


@pytest.mark.live
def test_p15_live_demo2_speed_profile(tmp_path: Path) -> None:
    demo2 = REPO_ROOT / "examples" / "demo_2_maritime_ops"
    if not (demo2 / "docs").is_dir():
        pytest.skip("demo_2_maritime_ops not found.")

    brief = (demo2 / "brief.txt").read_text(encoding="utf-8").strip()

    # 1. Serial baseline (concurrency=1, case_reuse=False)
    cfg_before = ForgeConfig.from_env(
        require_api_key=True,
        concurrency=1,
        bypass_cache=True,
        runs_dir=tmp_path / "before_runs",
    )
    run_factory(
        brief=brief,
        docs_dir=demo2 / "docs",
        run_name="demo2-before-serial",
        auto=True,
        max_iter=0,
        holdout_frac=0.25,
        no_cache=True,
        case_reuse=False,
        print_progress=True,
        config=cfg_before,
    )
    m_before = _print_run_summary("DEMO2 BEFORE (serial, concurrency=1)", tmp_path / "before_runs" / "demo2-before-serial")

    # 2. Sped-up Phase 15 path (concurrency=4, dedup embeddings, batched evalgen waves, case_reuse=True)
    cfg_after = ForgeConfig.from_env(
        require_api_key=True,
        concurrency=4,
        bypass_cache=True,
        runs_dir=tmp_path / "after_runs",
    )
    run_factory(
        brief=brief,
        docs_dir=demo2 / "docs",
        run_name="demo2-after-concurrent",
        auto=True,
        max_iter=0,
        holdout_frac=0.25,
        no_cache=True,
        case_reuse=True,
        print_progress=True,
        config=cfg_after,
    )
    m_after = _print_run_summary("DEMO2 AFTER (concurrent=4 + dedup + reuse)", tmp_path / "after_runs" / "demo2-after-concurrent")
    assert m_after["usage"]["embedding_calls"] <= m_before["usage"]["embedding_calls"]
    assert m_after["usage"]["embedding_calls"] < 70  # Phase 14 unoptimized baseline used 73-74 embedding calls
    assert m_after["wall_clock_seconds"] < m_before["wall_clock_seconds"]


def _run_unseen_cli(tmp_path: Path, folder_name: str, run_name: str) -> Path:
    scen_dir = REPO_ROOT / "examples" / folder_name
    assert (scen_dir / "docs").is_dir()
    runs_dir = tmp_path / "runs"
    rc = forge_main(
        [
            "--brief",
            f"@{scen_dir / 'brief.txt'}",
            "--docs",
            str(scen_dir / "docs"),
            "--run-name",
            run_name,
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
    assert rc == 0, f"Unattended run {run_name} failed with rc={rc}"
    rdir = runs_dir / run_name
    for fname in ("report.md", "scorecard.md", "events.jsonl", "holdout_results.json", "eval_split.json"):
        assert (rdir / fname).is_file(), f"Missing {fname} in {run_name}"
    return rdir


@pytest.mark.live
def test_p15_live_u1_it_helpdesk_unattended(tmp_path: Path) -> None:
    rdir = _run_unseen_cli(tmp_path, "u1_it_helpdesk_sop", "live-u1-helpdesk")
    _print_run_summary("U1 IT HELPDESK", rdir)
    gen_audit = json.loads((rdir / "generation_audit.json").read_text(encoding="utf-8"))
    selected_tools = gen_audit.get("selected_tools", [])
    final_tools = AgentDefinition.from_yaml((rdir / "agent_final.yaml").read_text(encoding="utf-8")).tools
    assert selected_tools == []
    assert final_tools == []


@pytest.mark.live
def test_p15_live_u2_civic_transit_unattended(tmp_path: Path) -> None:
    rdir = _run_unseen_cli(tmp_path, "u2_civic_transit_rules", "live-u2-transit")
    _print_run_summary("U2 CIVIC TRANSIT (MESSY + CONFLICT)", rdir)


@pytest.mark.live
def test_p15_live_u3_electronics_csv_unattended(tmp_path: Path) -> None:
    rdir = _run_unseen_cli(tmp_path, "u3_electronics_component_kit", "live-u3-electronics")
    _print_run_summary("U3 ELECTRONICS CSV+CALC", rdir)
    gen_audit = json.loads((rdir / "generation_audit.json").read_text(encoding="utf-8"))
    tools = set(gen_audit.get("selected_tools", []))
    final_tools = set(
        AgentDefinition.from_yaml((rdir / "agent_final.yaml").read_text(encoding="utf-8")).tools
    )
    assert {"calculator", "csv_lookup"}.issubset(tools)
    assert {"calculator", "csv_lookup"}.issubset(final_tools)
    assert "weather" not in tools and "weather" not in final_tools
    assert "current_date" not in tools and "current_date" not in final_tools


@pytest.mark.live
def test_p15_live_demo1_regression(tmp_path: Path) -> None:
    rdir = _run_unseen_cli(tmp_path, "demo_1_workplace_policy", "live-demo1-regression")
    m = _print_run_summary("DEMO1 REGRESSION", rdir)
    assert m["final_score"] >= 0.70
