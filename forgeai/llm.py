"""Reliable Gemini LLM and embedding client with retries, rate limiting, caching, and redaction."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import random
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Protocol, Sequence, Type, TypeVar

import httpx
try:
    import httpcore
except ImportError:  # pragma: no cover
    httpcore = None  # type: ignore[assignment]
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
try:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
except ImportError:  # pragma: no cover
    ChatOpenAI = None  # type: ignore[assignment,misc]
    OpenAIEmbeddings = None  # type: ignore[assignment,misc]
from pydantic import BaseModel, ValidationError

from forgeai.cache import DiskCache
from forgeai.config import ForgeConfig
from forgeai.schemas import BudgetUsage

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str, **variables: Any) -> str:
    """Load a markdown prompt from `forgeai/prompts/<name>.md` and render `{{var}}` placeholders."""
    filename = name if name.endswith(".md") else f"{name}.md"
    path = PROMPTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8")
    # Strip leading HTML documentation comment header before sending to model
    text = re.sub(r"^\s*<!--.*?-->\s*", "", text, count=1, flags=re.DOTALL)
    for key, val in variables.items():
        text = text.replace(f"{{{{{key}}}}}", str(val))
    leftover = re.findall(r"\{\{[a-zA-Z0-9_]+\}\}", text)
    if leftover:
        raise ValueError(f"Unresolved prompt placeholder(s) in {filename}: {leftover}")
    return text.strip()


T = TypeVar("T", bound=BaseModel)
_InT = TypeVar("_InT")
_OutT = TypeVar("_OutT")
ModelRole = Literal["generator", "agent", "judge"]


def run_bounded(
    items: Sequence[_InT],
    fn: Callable[[_InT], _OutT],
    *,
    max_workers: int = 1,
) -> list[_OutT]:
    """Run `fn(item)` over `items` with bounded concurrency, preserving exact input order."""
    seq = list(items)
    if not seq:
        return []
    workers = max(1, int(max_workers))
    if workers == 1 or len(seq) == 1:
        return [fn(item) for item in seq]

    results: list[Any] = [None] * len(seq)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(seq))) as pool:
        future_to_idx = {pool.submit(fn, item): idx for idx, item in enumerate(seq)}
        for fut in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[fut]
            results[idx] = fut.result()
    return results

_TRANSIENT_MARKERS = (
    "429",
    "resourceexhausted",
    "resource exhausted",
    "rate limit",
    "too many requests",
    "quota",
    "500",
    "502",
    "503",
    "504",
    "internal server error",
    "bad gateway",
    "service unavailable",
    "deadline exceeded",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "connection reset",
    "remoteprotocolerror",
    "server disconnected",
    "connection closed",
    "incomplete chunked read",
    "broken pipe",
    "reset by peer",
    "unexpected eof",
    "peer closed",
    "streamreset",
)

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{16,}"),
    re.compile(r"\bAQ\.[0-9A-Za-z_-]{12,}"),
    re.compile(
        r"((?:GOOGLE_API_KEY|GEMINI_API_KEY|OPENAI_API_KEY|API_KEY|SECRET_KEY|KEY)\s*[:=]\s*['\"]?)([A-Za-z0-9_.-]{16,})",
        re.IGNORECASE,
    ),
    re.compile(r"(Bearer\s+)([A-Za-z0-9_.-]{16,})", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_-])sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}"),
)


class ForgeLLMError(RuntimeError):
    """Base error for LLM client failures."""


class LLMCallError(ForgeLLMError):
    """Raised when an LLM or embedding call fails or exhausts retries."""


class StructuredOutputError(ForgeLLMError):
    """Raised when structured output validation fails after all retries."""


class BudgetExceededError(ForgeLLMError):
    """Raised when per-run call, token, or wall-clock budgets are exhausted."""


class ClockProtocol(Protocol):
    """Clock interface allowing deterministic fake clocks in tests."""

    def now(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """Default wall-clock implementation."""

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Replace any known secrets or key-like tokens in text with `***`."""
    redacted = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            redacted = redacted.replace(secret, "***")
    redacted = _SECRET_PATTERNS[0].sub("***", redacted)
    redacted = _SECRET_PATTERNS[1].sub("***", redacted)
    redacted = _SECRET_PATTERNS[2].sub(r"\1***", redacted)
    redacted = _SECRET_PATTERNS[3].sub(r"\1***", redacted)
    redacted = _SECRET_PATTERNS[4].sub("***", redacted)
    return redacted


class RedactingLogFilter(logging.Filter):
    """Logging filter that redacts API keys before emitting records."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, self._secrets)
        if record.args:
            record.args = tuple(
                redact_secrets(str(a), self._secrets) if isinstance(a, str) else a
                for a in record.args
            )
        return True


class RateLimiter:
    """Sliding-window requests-per-minute (RPM) limiter."""

    def __init__(self, rpm: int, clock: ClockProtocol | None = None) -> None:
        if rpm < 1:
            raise ValueError("rpm must be >= 1")
        self.rpm = rpm
        self._clock: ClockProtocol = clock or SystemClock()
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a request slot is available inside the 60s window."""
        while True:
            wait_seconds = 0.0
            with self._lock:
                now = self._clock.now()
                cutoff = now - 60.0
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.rpm:
                    self._timestamps.append(now)
                    return
                oldest = self._timestamps[0]
                wait_seconds = max(0.001, (oldest + 60.0) - now)
            self._clock.sleep(wait_seconds)


def _is_transient_error(exc: Exception) -> bool:
    transient_types: tuple[type[BaseException], ...] = (
        TimeoutError,
        ConnectionError,
        BrokenPipeError,
        ConnectionResetError,
        httpx.TimeoutException,
        httpx.TransportError,
    )
    if httpcore is not None:
        transient_types = transient_types + (
            httpcore.TimeoutException,
            httpcore.NetworkError,
            httpcore.ProtocolError,
        )

    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, transient_types):
            return True
        msg = f"{type(cur).__name__}: {cur}".lower()
        if any(marker in msg for marker in _TRANSIENT_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _extract_text_content(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _extract_usage(response: Any) -> tuple[int, int, int]:
    meta = getattr(response, "usage_metadata", None) or {}
    in_tok = 0
    out_tok = 0
    tot_tok = 0
    if isinstance(meta, dict):
        in_tok = int(meta.get("input_tokens", 0) or 0)
        out_tok = int(meta.get("output_tokens", 0) or 0)
        tot_tok = int(meta.get("total_tokens", in_tok + out_tok) or 0)
    if tot_tok == 0:
        rmeta = getattr(response, "response_metadata", None) or {}
        tu = rmeta.get("token_usage") if isinstance(rmeta, dict) else None
        if isinstance(tu, dict):
            in_tok = int(tu.get("prompt_tokens", in_tok) or in_tok)
            out_tok = int(tu.get("completion_tokens", out_tok) or out_tok)
            tot_tok = int(tu.get("total_tokens", in_tok + out_tok) or (in_tok + out_tok))
    return (in_tok, out_tok, tot_tok)


def _normalize_messages(
    prompt_or_messages: str | list[BaseMessage],
    system_prompt: str | None = None,
) -> list[BaseMessage]:
    msgs: list[BaseMessage] = []
    if system_prompt:
        msgs.append(SystemMessage(content=system_prompt))
    if isinstance(prompt_or_messages, str):
        msgs.append(HumanMessage(content=prompt_or_messages))
    else:
        msgs.extend(prompt_or_messages)
    return msgs


def _serialize_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    return [
        {"type": getattr(m, "type", type(m).__name__), "content": m.content}
        for m in messages
    ]


class LLMClient:
    """Unified gateway for all Gemini chat and embedding operations."""

    def __init__(
        self,
        config: ForgeConfig,
        *,
        chat_factory: Callable[[str, float], Any] | None = None,
        embeddings_factory: Callable[[str], Any] | None = None,
        cache: DiskCache | None = None,
        clock: ClockProtocol | None = None,
    ) -> None:
        self.config = config
        self.clock: ClockProtocol = clock or SystemClock()
        self._start_time = self.clock.now()
        self._rng = random.Random(config.seed)
        self._rate_limiter = RateLimiter(rpm=config.rpm, clock=self.clock)
        self._semaphore = threading.BoundedSemaphore(config.concurrency)
        self._usage_lock = threading.Lock()
        self.usage = BudgetUsage()
        self._call_profile: dict[str, dict[str, Any]] = {}
        self.cache = cache or DiskCache(config.cache_dir)
        self._chat_factory = chat_factory or self._default_chat_factory
        self._embeddings_factory = embeddings_factory or self._default_embeddings_factory

    def _secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self.config.google_api_key:
            secrets.append(self.config.google_api_key)
        if self.config.openai_api_key:
            secrets.append(self.config.openai_api_key)
        return tuple(secrets)

    def _redact(self, text: str) -> str:
        return redact_secrets(text, self._secrets())

    def _is_openai_model(self, model_name: str) -> bool:
        low = model_name.strip().lower()
        if "gemini" in low:
            return False
        if low.startswith(("gpt-", "o1", "o3", "o4", "text-embedding-")):
            return True
        return self.config.provider == "openai"

    def _default_chat_factory(self, model_name: str, temperature: float) -> Any:
        if self._is_openai_model(model_name):
            if ChatOpenAI is None:
                raise ImportError("langchain-openai is required for OpenAI models.")
            kwargs: dict[str, Any] = {
                "model": model_name,
                "api_key": self.config.openai_api_key,
                "temperature": temperature,
                "timeout": self.config.timeout_seconds,
                "max_retries": 0,
            }
            if self.config.openai_base_url:
                kwargs["base_url"] = self.config.openai_base_url
            return ChatOpenAI(**kwargs)
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=self.config.google_api_key,
            temperature=temperature,
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )

    def _default_embeddings_factory(self, model_name: str) -> Any:
        if self._is_openai_model(model_name):
            if OpenAIEmbeddings is None:
                raise ImportError("langchain-openai is required for OpenAI embeddings.")
            kwargs: dict[str, Any] = {
                "model": model_name,
                "api_key": self.config.openai_api_key,
            }
            if self.config.openai_base_url:
                kwargs["base_url"] = self.config.openai_base_url
            return OpenAIEmbeddings(**kwargs)
        return GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=self.config.google_api_key,
        )

    def model_for_role(self, role: ModelRole) -> str:
        if role == "generator":
            return self.config.generator_model
        if role == "agent":
            return self.config.agent_model
        if role == "judge":
            return self.config.judge_model
        raise ValueError(f"Unknown model role: {role}")

    def _check_budget(self) -> None:
        with self._usage_lock:
            elapsed = max(0.0, self.clock.now() - self._start_time)
            self.usage.elapsed_seconds = elapsed
            if self.usage.llm_calls >= self.config.max_llm_calls:
                raise BudgetExceededError(
                    f"LLM call budget exhausted ({self.usage.llm_calls}/{self.config.max_llm_calls})."
                )
            if self.usage.total_tokens >= self.config.max_tokens:
                raise BudgetExceededError(
                    f"Token budget exhausted ({self.usage.total_tokens}/{self.config.max_tokens})."
                )
            if elapsed >= self.config.max_wall_seconds:
                raise BudgetExceededError(
                    f"Wall-clock budget exhausted ({elapsed:.1f}s/{self.config.max_wall_seconds:.1f}s)."
                )

    def _record_usage(
        self,
        *,
        llm_calls: int = 0,
        embedding_calls: int = 0,
        in_tok: int = 0,
        out_tok: int = 0,
        tot_tok: int = 0,
        cache_hits: int = 0,
    ) -> None:
        with self._usage_lock:
            self.usage.llm_calls += llm_calls
            self.usage.embedding_calls += embedding_calls
            self.usage.input_tokens += in_tok
            self.usage.output_tokens += out_tok
            self.usage.total_tokens += tot_tok
            self.usage.cache_hits += cache_hits
            self.usage.elapsed_seconds = max(0.0, self.clock.now() - self._start_time)

    def _record_call_timing(
        self, label: str, api_seconds: float, wait_seconds: float = 0.0
    ) -> None:
        with self._usage_lock:
            entry = self._call_profile.setdefault(
                label, {"count": 0, "total_seconds": 0.0, "wait_seconds": 0.0}
            )
            entry["count"] = int(entry["count"]) + 1
            entry["total_seconds"] = float(entry["total_seconds"]) + max(0.0, float(api_seconds))
            entry["wait_seconds"] = float(entry.get("wait_seconds", 0.0)) + max(
                0.0, float(wait_seconds)
            )

    def get_call_profile(self) -> dict[str, dict[str, Any]]:
        """Return per-call-type count, API latency, and rate-limit wait summary."""
        with self._usage_lock:
            out: dict[str, dict[str, Any]] = {}
            for label in sorted(self._call_profile):
                raw = self._call_profile[label]
                cnt = int(raw["count"])
                tot = float(raw["total_seconds"])
                wait = float(raw.get("wait_seconds", 0.0))
                out[label] = {
                    "count": cnt,
                    "total_seconds": round(tot, 3),
                    "mean_seconds": round(tot / cnt, 3) if cnt else 0.0,
                    "wait_seconds": round(wait, 3),
                    "mean_wait_seconds": round(wait / cnt, 3) if cnt else 0.0,
                }
            return out

    def _execute_with_retry(
        self,
        fn: Callable[[], Any],
        *,
        is_embedding: bool = False,
        call_label: str | None = None,
    ) -> Any:
        label = call_label or ("embedding:call" if is_embedding else "llm:call")
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            self._check_budget()
            try:
                wait_start = time.perf_counter()
                with self._semaphore:
                    self._rate_limiter.acquire()
                    api_start = time.perf_counter()
                    wait_seconds = max(0.0, api_start - wait_start)
                    result = fn()
                    api_seconds = max(0.0, time.perf_counter() - api_start)
                self._record_call_timing(label, api_seconds, wait_seconds)
                return result
            except BudgetExceededError:
                raise
            except Exception as exc:
                # Never retry schema validation failures as transient transport errors
                if isinstance(exc, (ValidationError, json.JSONDecodeError)):
                    raise
                if not _is_transient_error(exc):
                    safe_msg = self._redact(f"{type(exc).__name__}: {exc}")
                    logger.error("Non-retryable LLM error: %s", safe_msg)
                    raise LLMCallError(safe_msg) from None
                last_exc = exc
                if attempt >= self.config.max_retries:
                    break
                delay = (0.5 * (2**attempt)) + self._rng.uniform(0.0, 0.25)
                logger.warning(
                    "Transient %s error on attempt %d/%d; backing off %.2fs",
                    "embedding" if is_embedding else "LLM",
                    attempt + 1,
                    self.config.max_retries + 1,
                    delay,
                )
                self.clock.sleep(delay)

        safe_msg = self._redact(
            f"Exhausted {self.config.max_retries + 1} attempts: {type(last_exc).__name__}: {last_exc}"
        )
        logger.error("%s", safe_msg)
        raise LLMCallError(safe_msg) from None

    def get_chat_model(self, role: ModelRole = "agent", temperature: float = 0.1) -> Any:
        """Return an underlying chat model instance for LangChain/LangGraph agents."""
        return self._chat_factory(self.model_for_role(role), temperature)

    def generate_text(
        self,
        prompt_or_messages: str | list[BaseMessage],
        *,
        role: ModelRole = "generator",
        temperature: float = 0.1,
        system_prompt: str | None = None,
        bypass_cache: bool = False,
        allow_empty: bool = False,
    ) -> str:
        """Generate a plain-text response with caching, rate limiting, and retries."""
        model_name = self.model_for_role(role)
        messages = _normalize_messages(prompt_or_messages, system_prompt=system_prompt)
        cache_bypass = self.config.bypass_cache or bypass_cache
        cache_key = self.cache.make_key(
            kind="text",
            model=model_name,
            temperature=temperature,
            messages=_serialize_messages(messages),
        )
        cached = self.cache.get(cache_key, bypass=cache_bypass)
        if cached is not None:
            cached_str = str(cached)
            if allow_empty or cached_str.strip():
                self._record_usage(cache_hits=1)
                return cached_str

        model = self._chat_factory(model_name, temperature)
        response = self._execute_with_retry(
            lambda: model.invoke(messages), call_label=f"{role}:text"
        )
        text = _extract_text_content(response)
        in_tok, out_tok, tot_tok = _extract_usage(response)
        self._record_usage(
            llm_calls=1, in_tok=in_tok, out_tok=out_tok, tot_tok=tot_tok
        )
        if not allow_empty and not text.strip():
            raise LLMCallError("LLM returned an empty response.")
        self.cache.set(cache_key, text)
        return text

    def generate_structured(
        self,
        prompt_or_messages: str | list[BaseMessage],
        schema: Type[T],
        *,
        role: ModelRole = "generator",
        temperature: float = 0.0,
        system_prompt: str | None = None,
        bypass_cache: bool = False,
    ) -> T:
        """Generate and validate a Pydantic v2 model via `with_structured_output`."""
        model_name = self.model_for_role(role)
        base_messages = _normalize_messages(prompt_or_messages, system_prompt=system_prompt)
        schema_json = schema.model_json_schema()
        cache_bypass = self.config.bypass_cache or bypass_cache
        cache_key = self.cache.make_key(
            kind="structured",
            model=model_name,
            temperature=temperature,
            schema=schema_json,
            messages=_serialize_messages(base_messages),
        )
        cached = self.cache.get(cache_key, bypass=cache_bypass)
        if cached is not None:
            try:
                parsed_cached = schema.model_validate(cached)
                self._record_usage(cache_hits=1)
                return parsed_cached
            except ValidationError as exc:
                logger.warning("Ignoring stale structured cache entry %s: %s", cache_key[:12], exc)

        model = self._chat_factory(model_name, temperature)
        structured = model.with_structured_output(schema, include_raw=True)
        attempt_messages = list(base_messages)
        last_error_text = ""

        for attempt in range(self.config.max_structured_retries + 1):
            usage_recorded = False
            try:
                raw_result = self._execute_with_retry(
                    lambda msgs=attempt_messages: structured.invoke(msgs),
                    call_label=f"{role}:structured",
                )
                if isinstance(raw_result, dict) and "parsed" in raw_result:
                    raw_msg = raw_result.get("raw")
                    in_tok, out_tok, tot_tok = _extract_usage(raw_msg)
                    self._record_usage(
                        llm_calls=1, in_tok=in_tok, out_tok=out_tok, tot_tok=tot_tok
                    )
                    usage_recorded = True
                    if raw_result.get("parsing_error") is not None:
                        raise ValueError(str(raw_result["parsing_error"]))
                    parsed_obj = raw_result["parsed"]
                else:
                    self._record_usage(llm_calls=1)
                    usage_recorded = True
                    parsed_obj = raw_result

                validated = (
                    parsed_obj
                    if isinstance(parsed_obj, schema)
                    else schema.model_validate(parsed_obj)
                )
                self.cache.set(cache_key, validated.model_dump(mode="json"))
                return validated
            except (LLMCallError, BudgetExceededError):
                raise
            except Exception as exc:
                if not usage_recorded and isinstance(
                    exc, (ValidationError, ValueError, json.JSONDecodeError)
                ):
                    self._record_usage(llm_calls=1)
                last_error_text = self._redact(f"{type(exc).__name__}: {exc}")
                logger.warning(
                    "Structured output validation failed (%d/%d): %s",
                    attempt + 1,
                    self.config.max_structured_retries + 1,
                    last_error_text,
                )
                if attempt >= self.config.max_structured_retries:
                    break
                feedback = (
                    f"Your previous response failed schema validation with validation error:\n"
                    f"{last_error_text}\n"
                    f"Return a valid object matching schema `{schema.__name__}`."
                )
                attempt_messages = list(base_messages) + [HumanMessage(content=feedback)]

        raise StructuredOutputError(
            f"Failed to produce valid `{schema.__name__}` after "
            f"{self.config.max_structured_retries + 1} attempts. Last error: {last_error_text}"
        )

    def embed_texts(
        self,
        texts: list[str],
        *,
        bypass_cache: bool = False,
        batch_size: int = 50,
    ) -> list[list[float]]:
        """Embed a list of texts using Gemini embeddings with caching, batching, and retries."""
        if not texts:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        cache_bypass = self.config.bypass_cache or bypass_cache
        model_name = self.config.embedding_model

        results: list[list[float] | None] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for idx, text in enumerate(texts):
            key = self.cache.make_key(kind="embed", model=model_name, text=text)
            cached = self.cache.get(key, bypass=cache_bypass)
            if isinstance(cached, list):
                results[idx] = [float(x) for x in cached]
                self._record_usage(cache_hits=1)
            else:
                uncached_indices.append(idx)
                uncached_texts.append(text)

        if uncached_texts:
            embedder = self._embeddings_factory(model_name)
            for offset in range(0, len(uncached_texts), batch_size):
                sub_texts = uncached_texts[offset : offset + batch_size]
                sub_indices = uncached_indices[offset : offset + batch_size]
                vectors = self._execute_with_retry(
                    lambda batch=sub_texts: embedder.embed_documents(batch),
                    is_embedding=True,
                    call_label="embedding:embed_texts",
                )
                self._record_usage(embedding_calls=1)
                if len(vectors) != len(sub_texts):
                    raise LLMCallError(
                        f"Embedding count mismatch: expected {len(sub_texts)}, got {len(vectors)}."
                    )
                for idx, text, vec in zip(sub_indices, sub_texts, vectors):
                    float_vec = [float(x) for x in vec]
                    results[idx] = float_vec
                    key = self.cache.make_key(kind="embed", model=model_name, text=text)
                    self.cache.set(key, float_vec)

        return [v for v in results if v is not None]

    def embed_query(
        self,
        text: str,
        *,
        bypass_cache: bool = False,
    ) -> list[float]:
        """Embed a single query using Gemini query embeddings with caching and retries."""
        cache_bypass = self.config.bypass_cache or bypass_cache
        model_name = self.config.embedding_model
        key = self.cache.make_key(kind="embed_query", model=model_name, text=text)
        cached = self.cache.get(key, bypass=cache_bypass)
        if isinstance(cached, list):
            self._record_usage(cache_hits=1)
            return [float(x) for x in cached]

        embedder = self._embeddings_factory(model_name)
        if hasattr(embedder, "embed_query"):
            vec = self._execute_with_retry(
                lambda: embedder.embed_query(text),
                is_embedding=True,
                call_label="embedding:embed_query",
            )
            self._record_usage(embedding_calls=1)
            float_vec = [float(x) for x in vec]
            self.cache.set(key, float_vec)
            return float_vec

        vecs = self.embed_texts([text], bypass_cache=bypass_cache)
        return vecs[0]
