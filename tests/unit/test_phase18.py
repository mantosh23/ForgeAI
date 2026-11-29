"""Phase 18 verification tests: interview notes generation, path checks, sanity ordering, and drift detection."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from scripts.build_interview_notes import (
    TAG_PATTERN,
    build_interview_notes_markdown,
    collect_template_context,
    compute_judge_sanity_ordering,
    extract_referenced_paths,
    render_interview_notes,
)
from scripts.verify_artifacts import EXPECTED_EVIDENCE_RUNS, verify_repo_portability

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_p18_interview_notes_render_without_unresolved_tags_and_matches_committed_file() -> None:
    notes_path = REPO_ROOT / "docs" / "INTERVIEW_NOTES.md"
    assert notes_path.is_file(), "docs/INTERVIEW_NOTES.md must be generated and committed."
    rendered = build_interview_notes_markdown(REPO_ROOT)
    assert TAG_PATTERN.findall(rendered) == []
    assert notes_path.read_text(encoding="utf-8") == rendered, (
        "docs/INTERVIEW_NOTES.md drifted from docs/INTERVIEW_NOTES.template.md / artifacts. "
        "Re-run: python scripts/build_interview_notes.py"
    )


def test_p18_unknown_template_tag_fails_loudly() -> None:
    ctx = collect_template_context(REPO_ROOT)
    with pytest.raises(KeyError, match="missing_run.fake_metric"):
        render_interview_notes("Score: {{missing_run.fake_metric}}", ctx)


def test_p18_all_referenced_paths_exist_in_repo() -> None:
    notes_text = (REPO_ROOT / "docs" / "INTERVIEW_NOTES.md").read_text(encoding="utf-8")
    paths = extract_referenced_paths(notes_text)
    assert len(paths) >= 40
    missing = [rel for rel in paths if not (REPO_ROOT / rel).exists()]
    assert missing == [], f"Non-existent repo path(s) referenced in INTERVIEW_NOTES.md: {missing}"


def test_p18_all_required_sections_stages_questions_and_glossary_present() -> None:
    text = (REPO_ROOT / "docs" / "INTERVIEW_NOTES.md").read_text(encoding="utf-8")

    # Mermaid LangGraph flow + 11 stage headers
    assert "```mermaid" in text
    assert "flowchart TD" in text
    for stage_heading in (
        "### 2.1 Intake",
        "### 2.2 Groundability",
        "### 2.3 Generator",
        "### 2.4 Eval Generator",
        "### 2.5 Judge",
        "### 2.6 Critic-Optimizer",
        "### 2.7 Graph Orchestration & Resume",
        "### 2.8 Reporting",
        "### 2.9 Generic Runner",
        "### 2.10 Progress Events",
        "### 2.11 Streamlit UI",
    ):
        assert stage_heading in text, f"Missing stage heading: {stage_heading}"

    # Verify each of the 11 stage subsections includes the 6 required analysis prompts
    assert text.count("- **What it does**:") >= 11
    assert text.count("- **Why it is designed this way**:") >= 11
    assert text.count("- **Key code files and functions**:") >= 11
    assert text.count("- **Concrete example from a real run**:") >= 11
    assert text.count("- **What can go wrong**:") >= 11
    assert text.count("- **What I would improve next**:") >= 11

    # Distrust-your-pipeline + bias defenses + leakage guard + all 5 runs
    for needle in (
        "Distrust Your Pipeline",
        "Verbosity Bias",
        "Fluency Bias",
        "Position / Order Bias",
        "Self-Preference Bias",
        "HoldoutLeakageError",
        "100%",
        "Numbers Cheat Sheet",
    ):
        assert needle in text, f"Missing required topic: {needle}"

    for run_id in EXPECTED_EVIDENCE_RUNS:
        assert run_id in text, f"Missing run evidence in INTERVIEW_NOTES.md: {run_id}"

    # Verify all 25 numbered Q&As inside Section 6 + explicit required prompts
    sec6 = text.split("## 6.", 1)[1].split("## 7.", 1)[0]
    q_numbers = [int(m) for m in re.findall(r"(?m)^(\d+)\.\s+\*\*", sec6)]
    assert q_numbers == list(range(1, 26))
    for phrase in (
        "What would you do with more time?",
        "How does it avoid hallucinating gaps?",
        "What if the judge is wrong?",
        "How do you know evals are good?",
        "How would this scale?",
        "What happens when documents change?",
    ):
        assert phrase in text, f"Missing required interview Q: {phrase}"

    # Glossary terms
    for term in (
        "RAG (Retrieval-Augmented Generation)",
        "Chunking",
        "Top-k",
        "Groundedness",
        "LLM-as-Judge",
        "Position Bias",
        "Verbosity Bias",
        "Self-Preference Bias",
        "Rollback",
        "Held-Out Set",
        "Structured Outputs",
    ):
        assert term in text, f"Missing glossary term: {term}"


def test_p18_judge_sanity_ordering_and_artifact_drift_detection(tmp_path: Path) -> None:
    scores = compute_judge_sanity_ordering()
    b = float(scores["broken_score"])
    r = float(scores["always_refuse_score"])
    h = float(scores["hallucinator_score"])
    o = float(scores["oracle_score"])
    assert b < r < h < o
    assert b == pytest.approx(0.0)
    assert r == pytest.approx(0.25)
    assert h == pytest.approx(0.45)
    assert o == pytest.approx(1.0)

    # Mutate a copied holdout_results.json and verify rendered INTERVIEW_NOTES updates dynamically
    fake_runs = tmp_path / "runs"
    shutil.copytree(REPO_ROOT / "runs", fake_runs)
    h_path = fake_runs / "demo_run_2" / "holdout_results.json"
    data = json.loads(h_path.read_text(encoding="utf-8"))
    data["final_overall_score"] = 0.7777
    h_path.write_text(json.dumps(data), encoding="utf-8")

    mutated = build_interview_notes_markdown(REPO_ROOT, runs_root=fake_runs)
    committed = (REPO_ROOT / "docs" / "INTERVIEW_NOTES.md").read_text(encoding="utf-8")
    assert "0.7777" in mutated
    assert mutated != committed


def test_p18_notes_and_script_pass_portability_and_secret_scan() -> None:
    violations = verify_repo_portability(REPO_ROOT, include_runs=False)
    assert violations == [], f"Portability/secret violations found: {violations}"
