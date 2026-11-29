"""T1-1..T1-4: Spec tests for RAG loaders, chunking, persistence, retrieval, and inventory."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.rag import (
    RAGIndex,
    build_inventory,
    chunk_documents,
    load_documents,
)
from tests.conftest import FakeEmbeddings


def test_t11_loaders_handle_formats_empty_corrupt_and_scanned_pdf(
    fixtures_dir: Path,
) -> None:
    docs, warnings = load_documents(fixtures_dir)
    sources = {d.metadata["source"] for d in docs}

    assert "sample_guide.txt" in sources
    assert "sample_notes.md" in sources
    assert "two_page_manual.pdf" in sources
    assert "catalog_sample.csv" in sources
    assert "non_english.txt" in sources
    assert "empty_file.txt" not in sources
    assert "corrupted_doc.pdf" not in sources
    assert "scanned_empty.pdf" not in sources

    joined_warnings = "\n".join(warnings).lower()
    assert "empty_file.txt" in joined_warnings
    assert "corrupted_doc.pdf" in joined_warnings
    assert "scanned_empty.pdf" in joined_warnings
    assert "no extractable text" in joined_warnings

    pdf_pages = [d for d in docs if d.metadata["source"] == "two_page_manual.pdf"]
    assert len(pdf_pages) == 2
    assert {d.metadata["page"] for d in pdf_pages} == {1, 2}


def test_t12_chunking_respects_size_overlap_metadata_and_csv_headers(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    docs, _ = load_documents(fixtures_dir)
    chunks = chunk_documents(docs, chunk_size=220, chunk_overlap=30, csv_rows_per_chunk=4)
    assert len(chunks) > 0
    for ch in chunks:
        assert ch.page_content.strip() != ""
        assert "chunk_id" in ch.metadata
        assert "source" in ch.metadata

    csv_chunks = [c for c in chunks if c.metadata["source"] == "catalog_sample.csv"]
    assert len(csv_chunks) >= 3  # 10 rows / 4 per chunk => 3 chunks
    for c in csv_chunks:
        assert "item_id" in c.page_content
        assert "unit_price_usd" in c.page_content
        assert "row_range" in c.metadata

    # Very short doc still yields >= 1 chunk
    short_dir = tmp_path / "short_docs"
    short_dir.mkdir()
    (short_dir / "tiny.txt").write_text("Short fact: 42.", encoding="utf-8")
    short_docs, _ = load_documents(short_dir)
    short_chunks = chunk_documents(short_docs, chunk_size=500, chunk_overlap=50)
    assert len(short_chunks) == 1
    assert short_chunks[0].page_content == "Short fact: 42."


def test_t13_faiss_index_persist_and_retrieve_known_chunk(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    embedder = FakeEmbeddings(dim=32)
    index = RAGIndex.from_directory(
        docs_dir=fixtures_dir,
        embeddings=embedder,
        chunk_size=300,
        chunk_overlap=40,
    )
    save_dir = tmp_path / "faiss_store"
    index.save(save_dir)
    reloaded = RAGIndex.load(save_dir, embeddings=embedder)

    results = reloaded.retrieve("dome inverter 240V AC emergency breaker", top_k=4)
    assert len(results) >= 1
    sources = [r.chunk.metadata["source"] for r in results]
    assert "two_page_manual.pdf" in sources
    for r in results:
        assert 0.0 <= r.score <= 1.0


def test_t14_inventory_contains_headings_csv_columns_and_warnings(
    fixtures_dir: Path,
) -> None:
    inv = build_inventory(fixtures_dir)
    files_by_name = {f.filename: f for f in inv.files}

    assert "sample_notes.md" in files_by_name
    md_info = files_by_name["sample_notes.md"]
    assert any("Optical Alignment" in h for h in md_info.headings)

    csv_info = files_by_name["catalog_sample.csv"]
    assert "item_id" in csv_info.csv_columns
    assert "unit_price_usd" in csv_info.csv_columns
    assert csv_info.row_count == 10

    pdf_info = files_by_name["two_page_manual.pdf"]
    assert pdf_info.page_count == 2

    assert any("no extractable text" in w.lower() for w in inv.warnings)


def test_duplicate_docs_skipped_and_multiline_csv_supported(tmp_path: Path) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.txt").write_text("Unique calibration instructions.", encoding="utf-8")
    (d / "b_copy.txt").write_text("Unique calibration instructions.", encoding="utf-8")
    (d / "multi.csv").write_text(
        'code,notes\nX1,"Line one\nLine two"\nX2,"Simple"\n',
        encoding="utf-8",
    )

    docs, warnings = load_documents(d)
    sources = {doc.metadata["source"] for doc in docs}
    assert sources == {"a.txt", "multi.csv"}
    assert any("duplicate file" in w.lower() for w in warnings)

    inv = build_inventory(d)
    assert inv.readable_files == 2
    assert any("duplicate file" in w.lower() for w in inv.warnings)


def test_empty_corpus_index_save_load_and_score_threshold(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_docs"
    empty_dir.mkdir()
    (empty_dir / "zero.txt").write_text("", encoding="utf-8")

    embedder = FakeEmbeddings(dim=16)
    empty_idx = RAGIndex.from_directory(empty_dir, embeddings=embedder)
    save_dir = tmp_path / "empty_store"
    empty_idx.save(save_dir)
    reloaded = RAGIndex.load(save_dir, embeddings=embedder)
    assert reloaded.retrieve("anything", top_k=3) == []

    nonempty_dir = tmp_path / "one_doc"
    nonempty_dir.mkdir()
    (nonempty_dir / "note.txt").write_text("Alpha beta gamma delta.", encoding="utf-8")
    idx = RAGIndex.from_directory(nonempty_dir, embeddings=embedder)
    assert idx.retrieve("Alpha", top_k=2, score_threshold=0.9999) == []

