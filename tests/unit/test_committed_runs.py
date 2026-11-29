"""Phase 17 artifact gate test validating committed run evidence and `docs/EVIDENCE.md` parity."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_evidence_index import build_evidence_markdown
from scripts.verify_artifacts import EXPECTED_EVIDENCE_RUNS, verify_repo_portability, verify_run_dir

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_committed_runs_artifact_gate() -> None:
    repo_violations = verify_repo_portability(REPO_ROOT, include_runs=False)
    assert repo_violations == [], "Repo portability/secret failure:\n" + "\n".join(repo_violations)

    runs_root = REPO_ROOT / "runs"
    run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    found_names = {p.name for p in run_dirs}
    missing = [name for name in EXPECTED_EVIDENCE_RUNS if name not in found_names]
    assert not missing, f"Missing committed evidence run(s): {missing}"

    all_errors: list[str] = []
    for rdir in run_dirs:
        all_errors.extend(verify_run_dir(rdir, repo_root=REPO_ROOT))
        meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
        assert int(meta.get("artifact_version", 1) or 1) >= 2
        assert (rdir / "optimizer_summary.json").is_file()
        assert (rdir / "baselines.json").is_file()
    assert not all_errors, "Artifact verification failed:\n" + "\n".join(all_errors)

    demo1_req = json.loads((runs_root / "demo_run_1" / "requirements.json").read_text(encoding="utf-8"))
    assert demo1_req.get("approval", {}).get("approved") is True
    assert demo1_req["approval"]["mode"] == "cli"
    assert demo1_req["approval"]["edited"] is False

    evidence_path = REPO_ROOT / "docs" / "EVIDENCE.md"
    assert evidence_path.is_file(), "Missing docs/EVIDENCE.md evidence index."
    expected_md = build_evidence_markdown(runs_root)
    assert evidence_path.read_text(encoding="utf-8") == expected_md
