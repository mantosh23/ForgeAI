"""Configuration management and environment loading for ForgeAI."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal, Sequence

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

# Domain-agnostic capability intent lexicons used by deterministic tool selection validation.
TOOL_INTENT_LEXICONS: dict[str, tuple[str, ...]] = {
    "calculator": (
        "calculate",
        "calculates",
        "calculating",
        "calculation",
        "calculations",
        "compute",
        "computes",
        "computing",
        "computation",
        "work out",
        "figure out",
        "add up",
        "derive",
        "total cost",
        "total costs",
        "total price",
        "total amount",
        "total fee",
        "total sum",
        "combined cost",
        "calculate the total",
        "compute the total",
        "sum",
        "sums",
        "sum of",
        "estimate",
        "estimates",
        "estimating",
        "convert",
        "converts",
        "converting",
        "percentage",
        "percentages",
        "percent",
        "how much it would cost",
        "how much would it cost",
        "how much does it cost",
        "how much will it cost",
        "would cost",
        "will cost",
        "arithmetic",
        "multiply",
        "divide",
        "subtract",
        "subtotal",
        "subtotals",
        "average",
        "ratio",
    ),
    "csv_lookup": (
        "look up",
        "lookup",
        "lookups",
        "find the record",
        "find records",
        "find which item",
        "which item",
        "item to reorder",
        "check stock",
        "in stock",
        "stock level",
        "check availability",
        "availability in",
        "check status",
        "filter",
        "inventory",
        "catalog",
        "csv",
        "spreadsheet",
        "sheet",
        "table",
        "tables",
        "rows",
        "records",
        "matching entries",
        "part number",
        "sku",
        "item code",
        "below reorder",
        "reorder point",
        "reorder threshold",
    ),
    "weather": (
        "current weather",
        "weather",
        "forecast",
        "meteorological",
        "precipitation",
        "rainfall",
        "rain",
        "snow",
        "thunderstorms",
        "wind speed",
        "high winds",
        "humidity",
        "temperature",
        "outdoor conditions",
        "climate conditions",
    ),
    "current_date": (
        "today",
        "as of today",
        "today's date",
        "current date",
        "current year",
        "current month",
        "current time",
        "right now",
        "as of now",
        "how many days until",
        "how many days since",
        "how many days remain",
        "days remaining",
        "days until",
        "deadline relative to now",
        "is it expired",
        "is expired",
        "has passed",
        "currently valid",
        "relative date",
    ),
}


def text_matches_lexicon(text: str, phrases: Sequence[str]) -> bool:
    """Return True iff any phrase in `phrases` matches `text` on strict word boundaries."""
    low = " ".join(text.lower().split())
    if not low:
        return False
    for phrase in phrases:
        cleaned = " ".join(phrase.lower().split())
        if not cleaned:
            continue
        escaped = r"\s+".join(re.escape(part) for part in cleaned.split())
        if re.search(rf"\b{escaped}\b", low) is not None:
            return True
    return False

PLACEHOLDER_API_KEYS = {
    "",
    "your-google-api-key-here",
    "your-openai-api-key-here",
    "changeme",
    "placeholder",
}

# Model IDs verified via scripts/list_models.py and live generate_content probe on 2026-11-25.
VERIFIED_DEFAULT_MODELS: dict[str, str] = {
    "generator_model": "models/gemini-2.5-flash",
    "agent_model": "models/gemini-3.5-flash-lite",
    "judge_model": "models/gemini-3.5-flash",
    "embedding_model": "models/gemini-embedding-001",
}

# Low-token-cost OpenAI / ChatGPT model defaults preserving JUDGE_MODEL != AGENT_MODEL separation.
DEFAULT_OPENAI_MODELS: dict[str, str] = {
    "generator_model": "gpt-4o-mini",
    "agent_model": "gpt-4o-mini",
    "judge_model": "gpt-4.1-mini",
    "embedding_model": "text-embedding-3-small",
}


class ConfigurationError(Exception):
    """Raised when ForgeAI configuration is missing or violates safety/bias invariants."""


def _parse_env_int(name: str, default: str) -> int:
    raw = os.getenv(name, default).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Invalid integer for {name}: {raw!r}") from exc


def _parse_env_float(name: str, default: str) -> float:
    raw = os.getenv(name, default).strip()
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Invalid float for {name}: {raw!r}") from exc


class ForgeConfig(BaseModel):
    """Central configuration for models, reliability, caching, and run budgets."""

    google_api_key: str = Field(default="", repr=False)
    openai_api_key: str = Field(default="", repr=False)
    openai_base_url: str = Field(default="")
    provider: Literal["auto", "gemini", "openai"] = Field(default="auto")
    generator_model: str
    agent_model: str
    judge_model: str
    embedding_model: str

    rpm: int = Field(default=30, ge=1)
    concurrency: int = Field(default=4, ge=1, le=16)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_structured_retries: int = Field(default=3, ge=0, le=10)

    max_llm_calls: int = Field(default=250, ge=1)
    max_tokens: int = Field(default=500_000, ge=1)
    max_wall_seconds: float = Field(default=1800.0, gt=0.0)

    cache_dir: Path = Field(default=Path(".forgeai_cache"))
    bypass_cache: bool = False
    runs_dir: Path = Field(default=Path("runs"))
    seed: int = 42
    holdout_frac: float = Field(default=0.25, ge=0.0, le=0.5)
    no_holdout: bool = False
    repeat_eval: int = Field(default=1, ge=1, le=20)
    repeat_patch_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    baseline_discrimination_threshold: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_models_and_invariants(self) -> "ForgeConfig":
        for field_name in (
            "generator_model",
            "agent_model",
            "judge_model",
            "embedding_model",
        ):
            val = getattr(self, field_name).strip()
            if not val:
                raise ConfigurationError(
                    f"{field_name} must be non-empty. Run scripts/list_models.py and configure valid Gemini models."
                )
            setattr(self, field_name, val)

        if self.judge_model.lower() == self.agent_model.lower():
            raise ConfigurationError(
                "JUDGE_MODEL must differ from AGENT_MODEL to avoid self-preference bias."
            )
        return self

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a serializable configuration summary with API keys redacted and paths portable."""
        data = self.model_dump(mode="json")
        if data.get("google_api_key"):
            data["google_api_key"] = "***"
        if data.get("openai_api_key"):
            data["openai_api_key"] = "***"
        repo_root = Path(__file__).resolve().parents[1]
        for path_key in ("cache_dir", "runs_dir"):
            raw_val = str(data.get(path_key) or "").strip()
            if not raw_val:
                continue
            p = Path(raw_val)
            if p.is_absolute():
                try:
                    resolved = p.resolve()
                    data[path_key] = (
                        resolved.relative_to(repo_root).as_posix()
                        if resolved.is_relative_to(repo_root)
                        else (p.name or path_key)
                    )
                except OSError:
                    data[path_key] = p.name or path_key
        return data

    @classmethod
    def from_env(
        cls,
        env_path: Path | None = None,
        require_api_key: bool = True,
        **overrides: Any,
    ) -> "ForgeConfig":
        """Load configuration from `.env` and environment variables."""
        if env_path is not None:
            load_dotenv(dotenv_path=env_path, override=False)
        else:
            load_dotenv(override=False)

        api_key = str(
            overrides.pop("google_api_key", os.getenv("GOOGLE_API_KEY", ""))
        ).strip()
        openai_key = str(
            overrides.pop("openai_api_key", os.getenv("OPENAI_API_KEY", ""))
        ).strip()
        openai_base_url = str(
            overrides.pop("openai_base_url", os.getenv("OPENAI_BASE_URL", ""))
        ).strip()
        raw_provider = str(
            overrides.pop("provider", os.getenv("FORGEAI_PROVIDER", "auto"))
        ).strip().lower()
        if raw_provider not in {"auto", "gemini", "openai"}:
            raise ConfigurationError(
                f"Invalid FORGEAI_PROVIDER={raw_provider!r}; expected 'auto', 'gemini', or 'openai'."
            )

        if not openai_key and api_key.startswith("sk-"):
            openai_key = api_key
            api_key = ""

        has_valid_google = bool(api_key and api_key not in PLACEHOLDER_API_KEYS)
        has_valid_openai = bool(openai_key and openai_key not in PLACEHOLDER_API_KEYS)

        if raw_provider == "openai" or (raw_provider == "auto" and has_valid_openai):
            selected_provider: Literal["gemini", "openai"] = "openai"
            base_models = DEFAULT_OPENAI_MODELS
        else:
            selected_provider = "gemini"
            base_models = VERIFIED_DEFAULT_MODELS

        if require_api_key:
            if selected_provider == "openai" and not has_valid_openai:
                raise ConfigurationError(
                    "OPENAI_API_KEY is missing or still set to a placeholder in .env."
                )
            if selected_provider == "gemini" and not has_valid_google:
                raise ConfigurationError(
                    "GOOGLE_API_KEY is missing or still set to a placeholder in .env."
                )

        defaults = {
            "provider": selected_provider,
            "openai_api_key": openai_key,
            "openai_base_url": openai_base_url,
            "generator_model": os.getenv(
                "FORGEAI_GENERATOR_MODEL", base_models["generator_model"]
            ),
            "agent_model": os.getenv(
                "FORGEAI_AGENT_MODEL", base_models["agent_model"]
            ),
            "judge_model": os.getenv(
                "FORGEAI_JUDGE_MODEL", base_models["judge_model"]
            ),
            "embedding_model": os.getenv(
                "FORGEAI_EMBEDDING_MODEL", base_models["embedding_model"]
            ),
            "rpm": _parse_env_int("FORGEAI_RPM", "30"),
            "concurrency": _parse_env_int("FORGEAI_CONCURRENCY", "4"),
            "timeout_seconds": _parse_env_float("FORGEAI_TIMEOUT_SECONDS", "60.0"),
            "max_llm_calls": _parse_env_int("FORGEAI_MAX_LLM_CALLS", "250"),
            "max_tokens": _parse_env_int("FORGEAI_MAX_TOKENS", "500000"),
            "max_wall_seconds": _parse_env_float("FORGEAI_MAX_WALL_SECONDS", "1800.0"),
            "holdout_frac": _parse_env_float("FORGEAI_HOLDOUT_FRAC", "0.25"),
            "repeat_patch_threshold": _parse_env_float("FORGEAI_REPEAT_PATCH_THRESHOLD", "0.90"),
            "baseline_discrimination_threshold": _parse_env_float(
                "FORGEAI_DISCRIMINATION_THRESHOLD", "0.20"
            ),
        }
        defaults.update(overrides)
        return cls(google_api_key=api_key, **defaults)
