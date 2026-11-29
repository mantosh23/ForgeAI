"""Phase 13 final repository hygiene, prompt-header, and artifact completeness tests."""

from __future__ import annotations

import json
from pathlib import Path

from forgeai.config import ForgeConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_PROMPT_HEADER_FIELDS = (
    "Purpose:",
    "Inputs:",
    "Expected output schema:",
    "Known failure modes:",
)


def test_all_prompts_have_required_metadata_headers() -> None:
    prompts_dir = REPO_ROOT / "forgeai" / "prompts"
    md_files = sorted(
        p for p in prompts_dir.rglob("*.md") if "synthetic_docs" not in p.parts
    )
    assert len(md_files) >= 18
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        assert text.lstrip().startswith("<!--"), f"Missing leading HTML comment in {path.name}"
        header_end = text.find("-->")
        assert header_end != -1, f"Unclosed HTML comment header in {path.name}"
        header = text[:header_end]
        for field in REQUIRED_PROMPT_HEADER_FIELDS:
            assert field in header, f"Prompt {path.name} missing header field '{field}'"


def test_env_example_and_gitignore_hygiene() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "your-google-api-key-here" in env_example
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert ".forgeai_cache/" in gitignore
    assert "\nruns/*\n" not in gitignore

    cfg = ForgeConfig.from_env(require_api_key=False)
    assert cfg.judge_model.lower() != cfg.agent_model.lower()


def test_demo_run_artifacts_complete_when_present() -> None:
    required_files = (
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
    )
    for run_name in ("demo_run_1", "demo_run_2"):
        rdir = REPO_ROOT / "runs" / run_name
        if not rdir.is_dir():
            continue
        for fname in required_files:
            assert (rdir / fname).is_file(), f"Missing {fname} in {run_name}"
        assert (rdir / "faiss_index" / "index.faiss").is_file()
        assert (rdir / "faiss_index" / "chunks.json").is_file()
        meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
        assert meta["config"]["google_api_key"] in {"", "***"}
        rep = (rdir / "report.md").read_text(encoding="utf-8")
        assert "## 10. Caveats" in rep
