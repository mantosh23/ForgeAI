"""Phase 0 live smoke tests: verify real Gemini chat (all roles) and embedding calls."""

from __future__ import annotations

import pytest

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient


@pytest.mark.live
def test_live_chat_and_embedding_smoke(tmp_path) -> None:
    config = ForgeConfig.from_env(cache_dir=tmp_path / "live_cache", bypass_cache=True)
    client = LLMClient(config=config)

    for role in ("generator", "agent", "judge"):
        reply = client.generate_text(
            "Reply with the single word OK.",
            role=role,
            temperature=0.0,
        )
        assert isinstance(reply, str) and len(reply.strip()) > 0
    assert client.usage.llm_calls == 3

    vectors = client.embed_texts(["ForgeAI phase 0 live smoke check"])
    assert len(vectors) == 1
    assert len(vectors[0]) > 10
    assert all(isinstance(x, float) for x in vectors[0])
