"""Shared pytest fixtures and test doubles for ForgeAI."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Type

import pytest
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from pydantic import BaseModel

load_dotenv()

PLACEHOLDER_KEYS = {
    "",
    "your-google-api-key-here",
    "changeme",
    "placeholder",
}


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Auto-skip @pytest.mark.live tests unless a real GOOGLE_API_KEY is configured."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    has_live_key = bool(api_key) and api_key not in PLACEHOLDER_KEYS
    if has_live_key:
        return
    skip_live = pytest.mark.skip(
        reason="GOOGLE_API_KEY is missing or placeholder; skipping live test."
    )
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


class FakeClock:
    """Thread-safe deterministic clock for testing rate limiting and retries without sleeping."""

    def __init__(self, start: float = 1000.0) -> None:
        self._now = start
        self.sleep_calls: list[float] = []
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._now

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            with self._lock:
                self.sleep_calls.append(seconds)
                self._now += seconds

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds


@dataclass
class FakeMessage:
    """Minimal message object mimicking LangChain AIMessage metadata."""

    content: str
    usage_metadata: dict[str, int] = field(
        default_factory=lambda: {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    )
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RecordedCall:
    """Captures one invocation received by FakeLLM."""

    messages: Any
    schema: Type[BaseModel] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)


class _StructuredFakeRunnable:
    """Simulates `llm.with_structured_output(schema)` behavior."""

    def __init__(
        self,
        parent: "FakeLLM",
        schema: Type[BaseModel],
        include_raw: bool = False,
    ) -> None:
        self._parent = parent
        self._schema = schema
        self._include_raw = include_raw

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        result = self._parent._next_response(
            messages=messages, schema=self._schema, kwargs=kwargs
        )
        if isinstance(result, BaseModel):
            parsed = result
        elif isinstance(result, dict):
            parsed = self._schema.model_validate(result)
        elif isinstance(result, str):
            parsed = self._schema.model_validate_json(result)
        else:
            parsed = self._schema.model_validate(result)

        if self._include_raw:
            return {
                "raw": AIMessage(
                    content=parsed.model_dump_json(),
                    usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                ),
                "parsed": parsed,
                "parsing_error": None,
            }
        return parsed


class FakeLLM:
    """Scripted LLM double supporting text, exceptions, and structured outputs."""

    def __init__(
        self,
        responses: list[Any] | None = None,
        model_name: str = "fake-gemini-model",
    ) -> None:
        self._queue: list[Any] = list(responses or [])
        self.model_name = model_name
        self.calls: list[RecordedCall] = []
        self.bound_tools: list[Any] = []
        self._lock = threading.Lock()

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "FakeLLM":
        """Record bound tools and return self so runner tool-calling tests inspect them."""
        self.bound_tools = list(tools)
        return self

    def queue(self, *items: Any) -> None:
        """Append additional scripted responses or exceptions."""
        self._queue.extend(items)

    def _next_response(
        self,
        messages: Any,
        schema: Type[BaseModel] | None = None,
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        with self._lock:
            self.calls.append(
                RecordedCall(messages=messages, schema=schema, kwargs=dict(kwargs or {}))
            )
            if not self._queue:
                raise RuntimeError("FakeLLM response queue exhausted.")
            item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item) and not isinstance(item, type):
            return item(messages, schema)
        return item

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        item = self._next_response(messages=messages, schema=None, kwargs=kwargs)
        if isinstance(item, AIMessage):
            return item
        if hasattr(item, "content") or hasattr(item, "tool_calls"):
            return AIMessage(
                content=str(getattr(item, "content", "")),
                tool_calls=list(getattr(item, "tool_calls", []) or []),
                usage_metadata=getattr(
                    item,
                    "usage_metadata",
                    {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                ),
            )
        return AIMessage(
            content=str(item),
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )

    def with_structured_output(
        self, schema: Type[BaseModel], include_raw: bool = False, **kwargs: Any
    ) -> _StructuredFakeRunnable:
        return _StructuredFakeRunnable(self, schema=schema, include_raw=include_raw)


class FakeEmbeddings:
    """Deterministic lightweight embeddings double for unit tests."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for idx, ch in enumerate(text.encode("utf-8")):
            vec[idx % self.dim] += ((ch % 31) + 1) / 31.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append([text])
        return self._vector(text)


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures" / "docs"
