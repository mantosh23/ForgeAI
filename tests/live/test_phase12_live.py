"""Phase 12 live smoke test: blind pairwise comparison + bundle export over Demo Run 1."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.compare import compare_run_versions
from forgeai.export import export_agent_bundle


@pytest.mark.live
def test_phase12_live_pairwise_compare_and_export_demo_run_1(tmp_path: Path) -> None:
    demo1 = Path("runs/demo_run_1")
    if not (demo1 / "agent_final.yaml").is_file():
        pytest.skip("runs/demo_run_1 not found; run Phase 10 first.")

    # Blind randomized A/B comparison on first 6 eval cases from demo_run_1 (v0 vs v2)
    cmp_out = tmp_path / "cmp"
    rep = compare_run_versions(run_dir=demo1, out_dir=cmp_out, max_cases=6)
    assert rep.total_compared == 6
    assert (cmp_out / "comparison.md").is_file()
    assert rep.agent_a_version == "v0"
    assert rep.agent_b_version != "v0"

    # Package portable bundle from runs/demo_run_1 cleanly
    bundle_dir = tmp_path / "exported_demo1"
    bundle = export_agent_bundle(run_dir=demo1, out_dir=bundle_dir)
    assert bundle.agent_path.is_file()
    assert (bundle_dir / "faiss_index" / "index.faiss").is_file()
    assert (bundle_dir / "faiss_index" / "chunks.json").is_file()
    assert (bundle_dir / "faiss_index" / "meta.json").is_file()
    assert bundle.card_path.is_file()
    assert bundle.cli_script_path.is_file()
