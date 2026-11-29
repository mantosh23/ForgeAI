"""Structured CSV lookup tool supporting exact, fuzzy, and numeric comparison filters."""

from __future__ import annotations

import csv
import io
import operator
import re
from pathlib import Path
from typing import Any, Literal

from rapidfuzz import fuzz

_NUM_OP_MAP = {
    "<=": operator.le,
    ">=": operator.ge,
    "!=": operator.ne,
    "==": operator.eq,
    "=": operator.eq,
    "<": operator.lt,
    ">": operator.gt,
}

_NUM_FILTER_RE = re.compile(r"^\s*(<=|>=|!=|==|=|<|>)?\s*(-?\d+(?:\.\d+)?)\s*$")


def _parse_numeric_cell(raw: str) -> float | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").replace("%", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_numeric_filter(expr: str) -> tuple[Any, float] | None:
    match = _NUM_FILTER_RE.match(expr)
    if not match:
        return None
    op_str = match.group(1) or "=="
    target = float(match.group(2))
    return _NUM_OP_MAP[op_str], target


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    raw_bytes = path.read_bytes()
    text: str | None = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None or not text.strip():
        return [], []
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return [], []
    headers = [h.strip() for h in reader.fieldnames if h is not None]
    rows: list[dict[str, str]] = []
    for row in reader:
        cleaned = {k.strip(): (v.strip() if v is not None else "") for k, v in row.items() if k is not None}
        if any(cleaned.values()):
            rows.append(cleaned)
    return headers, rows


def csv_lookup(
    *,
    csv_paths: list[Path | str],
    column: str,
    value: str,
    mode: Literal["exact", "fuzzy", "numeric"] = "exact",
    file_name: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Query CSV files by column and filter value with exact, fuzzy, or numeric matching."""
    paths = [Path(p) for p in csv_paths if Path(p).is_file()]
    if file_name:
        paths = [p for p in paths if p.name == file_name or file_name in p.name]
    if not paths:
        return {"ok": False, "error": "No matching CSV files available for lookup.", "rows": []}

    col_query = column.strip()
    if not col_query:
        return {"ok": False, "error": "Column name must be non-empty.", "rows": []}

    parsed_numeric: tuple[Any, float] | None = None
    if mode == "numeric":
        parsed_numeric = _parse_numeric_filter(value)
        if parsed_numeric is None:
            return {
                "ok": False,
                "error": f"Invalid numeric filter expression: '{value}'. Expected e.g. '< 50', '>= 10', or '42'.",
                "rows": [],
            }

    available_columns: set[str] = set()
    column_matched_any_file = False
    matched_rows: list[tuple[float, dict[str, Any]]] = []

    for path in paths:
        headers, rows = _read_csv_rows(path)
        available_columns.update(headers)
        actual_col = next((h for h in headers if h.lower() == col_query.lower()), None)
        if actual_col is None:
            continue
        column_matched_any_file = True

        for row in rows:
            cell = row.get(actual_col, "")
            if mode == "exact":
                if cell.lower() == value.strip().lower():
                    out = dict(row)
                    out["_source_file"] = path.name
                    matched_rows.append((100.0, out))
            elif mode == "fuzzy":
                q_low = value.strip().lower()
                c_low = cell.lower()
                score = (
                    100.0
                    if q_low and q_low in c_low
                    else float(max(fuzz.partial_ratio(q_low, c_low), fuzz.WRatio(q_low, c_low)))
                )
                if score >= 75.0:
                    out = dict(row)
                    out["_source_file"] = path.name
                    matched_rows.append((score, out))
            elif mode == "numeric" and parsed_numeric is not None:
                op_fn, target = parsed_numeric
                num_val = _parse_numeric_cell(cell)
                if num_val is not None and op_fn(num_val, target):
                    out = dict(row)
                    out["_source_file"] = path.name
                    matched_rows.append((100.0, out))

    if not column_matched_any_file:
        return {
            "ok": False,
            "error": (
                f"Column '{column}' not found. Available columns: "
                f"{sorted(available_columns)}"
            ),
            "rows": [],
        }

    matched_rows.sort(key=lambda pair: pair[0], reverse=True)
    limited = [row for _, row in matched_rows[: max(1, limit)]]
    return {
        "ok": True,
        "column": col_query,
        "mode": mode,
        "count": len(limited),
        "rows": limited,
    }
