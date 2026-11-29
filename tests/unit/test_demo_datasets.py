"""Verify the two Phase 10 demonstration corpora load cleanly across PDF, MD, TXT, and CSV."""

from __future__ import annotations

from pathlib import Path

from forgeai.forge import main as forge_main
from forgeai.rag import RAGIndex, build_inventory
from scripts.build_demo_datasets import build_demo_datasets
from tests.conftest import FakeEmbeddings


def test_demo_datasets_ingest_and_dry_run_cleanly(tmp_path: Path, capsys) -> None:
    d1, d2 = build_demo_datasets(base_dir=tmp_path / "examples")

    inv1 = build_inventory(d1 / "docs")
    assert inv1.readable_files == 3
    assert inv1.warnings == []
    assert inv1.csv_paths == []
    idx1 = RAGIndex.from_directory(d1 / "docs", embeddings=FakeEmbeddings(dim=16))
    pdf_chunks = [c for c in idx1.chunks if c.metadata["source"] == "benefits_overview.pdf"]
    assert len({c.metadata.get("page") for c in pdf_chunks}) == 2

    inv2 = build_inventory(d2 / "docs")
    assert inv2.readable_files == 3
    assert inv2.warnings == []
    assert len(inv2.csv_paths) == 1
    idx2 = RAGIndex.from_directory(d2 / "docs", embeddings=FakeEmbeddings(dim=16))
    assert any(c.metadata["source"] == "inventory_spares.csv" for c in idx2.chunks)

    # CLI --dry-run works on both @brief.txt paths
    assert (
        forge_main(
            ["--brief", f"@{d1 / 'brief.txt'}", "--docs", str(d1 / "docs"), "--dry-run"]
        )
        == 0
    )
    out1 = capsys.readouterr().out
    assert "benefits_overview.pdf" in out1

    assert (
        forge_main(
            ["--brief", f"@{d2 / 'brief.txt'}", "--docs", str(d2 / "docs"), "--dry-run"]
        )
        == 0
    )
    out2 = capsys.readouterr().out
    assert "inventory_spares.csv" in out2
