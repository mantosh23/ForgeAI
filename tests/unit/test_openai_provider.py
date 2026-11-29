"""Unit tests for dual-provider OpenAI / ChatGPT support, redaction, and routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from forgeai.config import (
    DEFAULT_OPENAI_MODELS,
    VERIFIED_DEFAULT_MODELS,
    ConfigurationError,
    ForgeConfig,
)
from forgeai.llm import LLMClient, _extract_usage, redact_secrets
from scripts.verify_artifacts import scan_file_bytes


def test_provider_auto_detection_and_bias_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1. Google-only env stays strictly on Gemini defaults
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FORGEAI_PROVIDER", raising=False)
    monkeypatch.delenv("FORGEAI_GENERATOR_MODEL", raising=False)
    monkeypatch.delenv("FORGEAI_AGENT_MODEL", raising=False)
    monkeypatch.delenv("FORGEAI_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("FORGEAI_EMBEDDING_MODEL", raising=False)

    cfg_g = ForgeConfig.from_env(env_path=tmp_path / "missing.env")
    assert cfg_g.provider == "gemini"
    assert cfg_g.agent_model == VERIFIED_DEFAULT_MODELS["agent_model"]
    assert cfg_g.judge_model == VERIFIED_DEFAULT_MODELS["judge_model"]

    # 2. Setting OPENAI_API_KEY in auto mode selects OpenAI with low-cost models & JUDGE != AGENT
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-test-key")
    cfg_o = ForgeConfig.from_env(env_path=tmp_path / "missing.env")
    assert cfg_o.provider == "openai"
    assert cfg_o.agent_model == DEFAULT_OPENAI_MODELS["agent_model"]
    assert cfg_o.judge_model == DEFAULT_OPENAI_MODELS["judge_model"]
    assert cfg_o.judge_model != cfg_o.agent_model
    assert cfg_o.embedding_model == DEFAULT_OPENAI_MODELS["embedding_model"]
    safe = cfg_o.to_safe_dict()
    assert safe["google_api_key"] == "***"
    assert safe["openai_api_key"] == "***"

    # 3. Same judge and agent raises ConfigurationError even on OpenAI
    with pytest.raises(ConfigurationError):
        ForgeConfig(
            provider="openai",
            openai_api_key="dummy-openai-test-key",
            generator_model="gpt-4o-mini",
            agent_model="gpt-4o-mini",
            judge_model="gpt-4o-mini",
            embedding_model="text-embedding-3-small",
        )


def test_openai_factory_routing_usage_and_redaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import forgeai.llm as llm_mod

    seen_chat: list[dict[str, Any]] = []
    seen_emb: list[dict[str, Any]] = []

    class _StubChat:
        def __init__(self, **kw: Any) -> None:
            seen_chat.append(kw)

        def with_structured_output(self, schema: Any, **kw: Any) -> Any:
            return self

    class _StubEmb:
        def __init__(self, **kw: Any) -> None:
            seen_emb.append(kw)

    monkeypatch.setattr(llm_mod, "ChatOpenAI", _StubChat)
    monkeypatch.setattr(llm_mod, "OpenAIEmbeddings", _StubEmb)

    fake_sk = "sk-" + "proj-fake1234567890abcdef"
    cfg = ForgeConfig(
        provider="openai",
        openai_api_key=fake_sk,
        openai_base_url="https://example.invalid/v1",
        generator_model="gpt-4o-mini",
        agent_model="gpt-4o-mini",
        judge_model="gpt-4.1-mini",
        embedding_model="text-embedding-3-small",
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
    )
    client = LLMClient(config=cfg)
    assert client._is_openai_model("gpt-4o-mini") is True
    assert client._is_openai_model("models/gemini-2.5-flash") is False

    client._default_chat_factory("gpt-4o-mini", 0.0)
    client._default_embeddings_factory("text-embedding-3-small")
    assert seen_chat and seen_chat[0]["model"] == "gpt-4o-mini"
    assert seen_chat[0]["base_url"] == "https://example.invalid/v1"
    assert seen_emb and seen_emb[0]["model"] == "text-embedding-3-small"

    # Token usage fallback reads OpenAI response_metadata.token_usage cleanly
    class _FakeResp:
        usage_metadata = None
        response_metadata = {"token_usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}

    assert _extract_usage(_FakeResp()) == (11, 7, 18)

    # Secret redaction & byte scanner catch OpenAI keys without false-triggering normal hyphen words
    masked = redact_secrets(f"Header Bearer {fake_sk} task-1234567890abcdef")
    assert "proj-fake" not in masked and "task-1234567890abcdef" in masked

    bad = tmp_path / "leak.txt"
    bad.write_text("OPENAI_API_KEY=" + "sk-" + "abcd1234efgh5678ijkl\n", encoding="utf-8")
    assert any("OpenAI" in v or "Key assignment" in v for v in scan_file_bytes(bad, root=tmp_path))
