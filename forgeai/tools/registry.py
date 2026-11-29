"""Central tool registry with usage guidance, schemas, and LangChain tool adapters."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from forgeai.rag import reanchor_csv_paths
from forgeai.tools.calculator import calculate
from forgeai.tools.csv_lookup import csv_lookup
from forgeai.tools.current_date import get_current_date
from forgeai.tools.weather import get_weather


class CalculatorArgs(BaseModel):
    expression: str = Field(
        ..., description="Arithmetic or percentage expression, e.g. '(120 * 1.15) + 50'."
    )


class CsvLookupArgs(BaseModel):
    column: str = Field(..., description="Exact column name to filter on.")
    value: str = Field(
        ...,
        description="Target value or numeric filter expression (e.g. '< 50', '>= 10').",
    )
    mode: Literal["exact", "fuzzy", "numeric"] = Field(
        default="exact", description="Match mode: exact, fuzzy, or numeric."
    )
    file_name: str | None = Field(
        default=None, description="Optional CSV filename when multiple CSVs exist."
    )
    limit: int = Field(default=20, ge=1, le=100, description="Max rows to return.")


class WeatherArgs(BaseModel):
    location: str = Field(..., description="City or place name, e.g. 'Zurich'.")


class CurrentDateArgs(BaseModel):
    timezone_name: str = Field(
        default="UTC", description="IANA timezone name such as 'UTC' or 'Asia/Tokyo'."
    )


@dataclass(frozen=True)
class ToolSpec:
    """Declarative metadata and callable binding for a registered tool."""

    name: str
    description: str
    when_to_use: str
    when_not_to_use: str
    args_schema: dict[str, Any]
    pydantic_schema: type[BaseModel]
    func: Callable[..., dict[str, Any]]


class ToolRegistry:
    """Ordered registry of available tools for generator selection and agent runtime."""

    def __init__(self, specs: list[ToolSpec]) -> None:
        self._specs: dict[str, ToolSpec] = {spec.name: spec for spec in specs}

    def names(self) -> list[str]:
        return list(self._specs.keys())

    def has(self, name: str) -> bool:
        return name in self._specs

    def get(self, name: str) -> ToolSpec:
        if name not in self._specs:
            raise KeyError(f"Unknown tool: '{name}'. Available: {self.names()}")
        return self._specs[name]

    def all_specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def as_langchain_tools(self, selected_names: list[str]) -> list[StructuredTool]:
        """Instantiate LangChain StructuredTool wrappers strictly for `selected_names`."""
        tools: list[StructuredTool] = []
        for name in selected_names:
            spec = self.get(name)

            def _make_runner(fn: Callable[..., dict[str, Any]]) -> Callable[..., str]:
                def _runner(**kwargs: Any) -> str:
                    result = fn(**kwargs)
                    return json.dumps(result, ensure_ascii=False)

                return _runner

            tools.append(
                StructuredTool.from_function(
                    func=_make_runner(spec.func),
                    name=spec.name,
                    description=(
                        f"{spec.description} Use when: {spec.when_to_use} "
                        f"Avoid when: {spec.when_not_to_use}"
                    ),
                    args_schema=spec.pydantic_schema,
                )
            )
        return tools


def resolve_csv_paths(
    docs_dir: Path | str | None = None,
    csv_paths: Sequence[Path | str] | None = None,
) -> list[Path]:
    """Resolve CSV paths by re-anchoring relative references to `docs_dir`."""
    resolved = reanchor_csv_paths(docs_dir, csv_paths)
    if not resolved and docs_dir is not None:
        root = Path(docs_dir)
        if root.is_dir():
            resolved = sorted(root.rglob("*.csv"))
    return resolved


def build_default_registry(
    *,
    docs_dir: Path | str | None = None,
    csv_paths: Sequence[Path | str] | None = None,
    clock_fn: Callable[[], dt.datetime] | None = None,
    weather_client: httpx.Client | None = None,
) -> ToolRegistry:
    """Build the standard ForgeAI tool registry bound to optional run CSVs/dependencies."""
    resolved_csvs: list[Path] = resolve_csv_paths(docs_dir, csv_paths)

    def _bound_csv_lookup(
        column: str,
        value: str,
        mode: Literal["exact", "fuzzy", "numeric"] = "exact",
        file_name: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        return csv_lookup(
            csv_paths=resolved_csvs,
            column=column,
            value=value,
            mode=mode,
            file_name=file_name,
            limit=limit,
        )

    def _bound_weather(location: str) -> dict[str, Any]:
        return get_weather(location=location, client=weather_client)

    def _bound_date(timezone_name: str = "UTC") -> dict[str, Any]:
        return get_current_date(timezone_name=timezone_name, now_fn=clock_fn)

    specs = [
        ToolSpec(
            name="calculator",
            description="Safely evaluates arithmetic expressions and percentage calculations.",
            when_to_use="Questions requiring exact arithmetic, totals, differences, ratios, or percentages.",
            when_not_to_use="Simple text lookup or when no numeric computation is needed.",
            args_schema=CalculatorArgs.model_json_schema(),
            pydantic_schema=CalculatorArgs,
            func=calculate,
        ),
        ToolSpec(
            name="csv_lookup",
            description="Filters rows from attached CSV tables using exact, fuzzy, or numeric conditions.",
            when_to_use="Structured tabular records exist in CSV files and questions ask about specific rows, codes, or thresholds.",
            when_not_to_use="No CSV files exist in the document corpus or question is purely narrative.",
            args_schema=CsvLookupArgs.model_json_schema(),
            pydantic_schema=CsvLookupArgs,
            func=_bound_csv_lookup,
        ),
        ToolSpec(
            name="current_date",
            description="Returns the current date, time, and weekday in a specified IANA timezone.",
            when_to_use="Questions explicitly depend on today's date, current year/month, or relative deadlines.",
            when_not_to_use="Static historical or procedural questions unaffected by today's date.",
            args_schema=CurrentDateArgs.model_json_schema(),
            pydantic_schema=CurrentDateArgs,
            func=_bound_date,
        ),
        ToolSpec(
            name="weather",
            description="Fetches live current weather conditions (temperature, wind, humidity) for a named location.",
            when_to_use="Requirements explicitly call for real-time weather or location-dependent outdoor conditions.",
            when_not_to_use="Document-only Q&A with no explicit weather or live forecast requirement.",
            args_schema=WeatherArgs.model_json_schema(),
            pydantic_schema=WeatherArgs,
            func=_bound_weather,
        ),
    ]
    return ToolRegistry(specs)


def describe_registry(registry: ToolRegistry) -> str:
    """Return a deterministic text specification of all registered tools for the generator."""
    blocks: list[str] = []
    for spec in registry.all_specs():
        props = spec.args_schema.get("properties", {})
        arg_list = ", ".join(sorted(props.keys()))
        blocks.append(
            "\n".join(
                [
                    f"- Tool: {spec.name}",
                    f"  Description: {spec.description}",
                    f"  When to use: {spec.when_to_use}",
                    f"  When NOT to use: {spec.when_not_to_use}",
                    f"  Arguments: {arg_list}",
                ]
            )
        )
    return "\n\n".join(blocks)
