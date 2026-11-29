"""T0-2..T0-5: Tests for LLM reliability: retries, structured output, redaction, rate limit."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from forgeai.cache import DiskCache
from forgeai.config import ForgeConfig
from forgeai.llm import (
    BudgetExceededError,
    LLMCallError,
    LLMClient,
    RateLimiter,
    StructuredOutputError,
    redact_secrets,
)
from tests.conftest import FakeClock, FakeLLM


class SampleAnswer(BaseModel):
    topic: str = Field(..., min_length=2)
    confidence: float = Field(..., ge=0.0, le=1.0)


def _make_config(
    tmp_path: Path,
    *,
    api_key: str = "AIza" + "TestDummySecretKey9876543210",
    rpm: int = 60,
    max_calls: int = 100,
    bypass_cache: bool = True,
) -> ForgeConfig:
    return ForgeConfig(
        google_api_key=api_key,
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        rpm=rpm,
        concurrency=2,
        timeout_seconds=10.0,
        max_llm_calls=max_calls,
        max_tokens=100_000,
        max_wall_seconds=300.0,
        cache_dir=tmp_path / "cache",
        bypass_cache=bypass_cache,
    )


def test_t02_retry_on_429_then_succeed(tmp_path: Path, fake_clock: FakeClock) -> None:
    fake = FakeLLM(
        responses=[
            RuntimeError("429 ResourceExhausted: rate limit exceeded"),
            TimeoutError("504 Deadline Exceeded"),
            "Final success output",
        ]
    )
    client = LLMClient(
        config=_make_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    out = client.generate_text("Say hello", role="generator")
    assert out == "Final success output"
    assert len(fake.calls) == 3
    assert len(fake_clock.sleep_calls) == 2
    assert client.usage.llm_calls == 1


def test_t02_exhausted_retries_raise_typed_error(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(
        responses=[
            RuntimeError("429 Too Many Requests"),
            RuntimeError("503 Service Unavailable"),
            RuntimeError("500 Internal Server Error"),
            RuntimeError("502 Bad Gateway"),
        ]
    )
    client = LLMClient(
        config=_make_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    with pytest.raises(LLMCallError):
        client.generate_text("Hello", role="agent")


def test_t03_structured_retry_feeds_validation_error_and_succeeds(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(
        responses=[
            '{"topic": "x", "confidence": 2.5}',  # invalid: min_length=2 and le=1.0
            '{"topic": "Optics", "confidence": 0.9}',
        ]
    )
    client = LLMClient(
        config=_make_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    parsed = client.generate_structured("Extract topic", SampleAnswer, role="judge")
    assert parsed == SampleAnswer(topic="Optics", confidence=0.9)
    assert len(fake.calls) == 2
    second_prompt_text = str(fake.calls[1].messages)
    assert "validation error" in second_prompt_text.lower()


def test_t03_structured_retry_exhausted_raises_typed_error(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(
        responses=[
            "not json at all",
            '{"topic": ""}',
            '{"confidence": 99}',
            '{"still": "broken"}',
        ]
    )
    client = LLMClient(
        config=_make_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    with pytest.raises(StructuredOutputError):
        client.generate_structured("Extract", SampleAnswer, role="judge")
    assert len(fake.calls) == 4  # 1 initial + 3 retries


def test_t04_secret_redaction_in_exceptions_and_logs(
    tmp_path: Path, fake_clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "AIza" + "FakeSecretToken1234567890ABCD"
    assert secret not in redact_secrets(f"Failed with key={secret}", [secret])
    assert "***" in redact_secrets(f"Failed with key={secret}", [secret])

    fake = FakeLLM(responses=[RuntimeError(f"Bad request with key {secret}")])
    client = LLMClient(
        config=_make_config(tmp_path, api_key=secret),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    with caplog.at_level(logging.ERROR):
        with pytest.raises(LLMCallError) as exc_info:
            client.generate_text("Trigger failure", role="agent")

    assert secret not in str(exc_info.value)
    assert "***" in str(exc_info.value)
    for rec in caplog.records:
        assert secret not in rec.getMessage()


def test_t05_rate_limiter_respects_rpm_with_fake_clock(fake_clock: FakeClock) -> None:
    limiter = RateLimiter(rpm=6, clock=fake_clock)
    start = fake_clock.now()
    for _ in range(7):
        limiter.acquire()
    elapsed = fake_clock.now() - start
    # 6 requests per 60s window => 7th request must wait until 60s has elapsed
    assert elapsed >= 60.0


def test_budget_limit_blocks_excess_calls(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(responses=["ok-1", "ok-2"])
    client = LLMClient(
        config=_make_config(tmp_path, max_calls=1),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    assert client.generate_text("One", role="agent") == "ok-1"
    with pytest.raises(BudgetExceededError):
        client.generate_text("Two", role="agent")


def test_llm_uses_disk_cache_when_enabled(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(responses=["cached-answer", "fresh-answer"])
    cache = DiskCache(tmp_path / "disk_cache")
    client = LLMClient(
        config=_make_config(tmp_path, bypass_cache=False),
        chat_factory=lambda *_: fake,
        cache=cache,
        clock=fake_clock,
    )
    first = client.generate_text("Same prompt", role="generator")
    second = client.generate_text("Same prompt", role="generator")
    assert first == "cached-answer"
    assert second == "cached-answer"
    assert len(fake.calls) == 1

    fresh = client.generate_text("Same prompt", role="generator", bypass_cache=True)
    assert fresh == "fresh-answer"
    assert len(fake.calls) == 2


def test_empty_llm_response_rejected_and_not_cached(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(responses=["   ", "non-empty"])
    cache = DiskCache(tmp_path / "empty_cache")
    client = LLMClient(
        config=_make_config(tmp_path, bypass_cache=False),
        chat_factory=lambda *_: fake,
        cache=cache,
        clock=fake_clock,
    )
    with pytest.raises(LLMCallError):
        client.generate_text("Blank check", role="agent")
    # Cache must NOT contain the rejected empty result
    assert client.generate_text("Blank check", role="agent") == "non-empty"


def test_structured_include_raw_parsing_error_not_double_counted(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    class _RawParsingErrorModel:
        def __init__(self) -> None:
            self.calls = 0

        def with_structured_output(self, schema, include_raw=True):
            parent = self

            class _Runner:
                def invoke(self, msgs):
                    parent.calls += 1
                    if parent.calls == 1:
                        return {
                            "raw": None,
                            "parsed": None,
                            "parsing_error": ValueError("bad json"),
                        }
                    return {
                        "raw": None,
                        "parsed": SampleAnswer(topic="Optics", confidence=0.8),
                        "parsing_error": None,
                    }

            return _Runner()

    fake_model = _RawParsingErrorModel()
    client = LLMClient(
        config=_make_config(tmp_path),
        chat_factory=lambda *_: fake_model,
        clock=fake_clock,
    )
    result = client.generate_structured("Check", SampleAnswer, role="judge")
    assert result.topic == "Optics"
    assert client.usage.llm_calls == 2


def test_embed_texts_count_mismatch_raises_error(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    class _ShortEmbedder:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2]]  # deliberately fewer than len(texts)

    client = LLMClient(
        config=_make_config(tmp_path),
        embeddings_factory=lambda *_: _ShortEmbedder(),
        clock=fake_clock,
    )
    with pytest.raises(LLMCallError, match="count mismatch"):
        client.embed_texts(["one", "two"])


def test_redact_secrets_handles_bearer_and_case_insensitive_keys() -> None:
    fake_tok = "tok_" + "1234567890abcdef"
    fake_val = "secret_value_" + "987654321"
    sample = f"Authorization: Bearer {fake_tok} and API_KEY={fake_val}"
    redacted = redact_secrets(sample)
    assert fake_tok not in redacted
    assert fake_val not in redacted
    assert "***" in redacted


def test_wall_clock_and_token_budgets_enforced(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    fake = FakeLLM(responses=["ok", "ok-2"])
    cfg = _make_config(tmp_path)
    cfg.max_tokens = 15
    client = LLMClient(config=cfg, chat_factory=lambda *_: fake, clock=fake_clock)
    client.generate_text("first", role="agent")
    with pytest.raises(BudgetExceededError, match="Token budget"):
        client.generate_text("second", role="agent")

    cfg2 = _make_config(tmp_path)
    cfg2.max_wall_seconds = 5.0
    client2 = LLMClient(config=cfg2, chat_factory=lambda *_: fake, clock=fake_clock)
    fake_clock.advance(5.0)
    with pytest.raises(BudgetExceededError, match="Wall-clock budget"):
        client2.generate_text("late", role="agent")


def test_embed_texts_batches_large_inputs(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    batch_sizes: list[int] = []

    class _BatchTrackingEmbedder:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            batch_sizes.append(len(texts))
            return [[float(i), 1.0] for i, _ in enumerate(texts)]

    client = LLMClient(
        config=_make_config(tmp_path),
        embeddings_factory=lambda *_: _BatchTrackingEmbedder(),
        clock=fake_clock,
    )
    vecs = client.embed_texts([f"item-{i}" for i in range(120)], batch_size=50)
    assert len(vecs) == 120
    assert batch_sizes == [50, 50, 20]
    assert client.usage.embedding_calls == 3


