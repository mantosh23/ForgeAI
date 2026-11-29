"""Phase 1 live test: build real Gemini-embedded FAISS index on fixtures and retrieve."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex


@pytest.mark.live
def test_phase1_live_rag_index_and_retrieve(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    config = ForgeConfig.from_env(cache_dir=tmp_path / "live_cache", bypass_cache=True)
    client = LLMClient(config=config)

    index = RAGIndex.from_directory(
        docs_dir=fixtures_dir,
        embeddings=client,
        chunk_size=350,
        chunk_overlap=50,
    )
    persist_dir = tmp_path / "live_faiss"
    index.save(persist_dir)
    reloaded = RAGIndex.load(persist_dir, embeddings=client)

    hits = reloaded.retrieve(
        "How many days in advance can telescope slots be reserved?", top_k=3
    )
    assert len(hits) >= 1
    assert any("sample_guide.txt" == h.chunk.metadata["source"] for h in hits)
    assert any("14 days" in h.chunk.page_content for h in hits)
