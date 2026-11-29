"""Timezone-aware current date and time tool with injectable clock for testing."""

from __future__ import annotations

import datetime as dt
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def _default_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def get_current_date(
    timezone_name: str = "UTC",
    *,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> dict[str, Any]:
    """Return current date, time, and weekday in the requested IANA timezone (default UTC).

    Timezone handling:
    - Expects an IANA timezone name (e.g. ``"UTC"``, ``"America/New_York"``, ``"Asia/Tokyo"``).
    - If the injected ``now_fn`` yields a naive datetime, it is treated as UTC before
      converting to the target timezone.
    - Invalid timezone identifiers return a structured error instead of raising.
    """
    tz_label = (timezone_name or "UTC").strip()
    try:
        tz = ZoneInfo(tz_label)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return {"ok": False, "error": f"Unknown timezone: '{tz_label}'."}

    now = (now_fn or _default_now)()
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    localized = now.astimezone(tz)
    return {
        "ok": True,
        "timezone": tz_label,
        "date": localized.date().isoformat(),
        "time": localized.time().strftime("%H:%M:%S"),
        "iso_datetime": localized.isoformat(),
        "weekday": localized.strftime("%A"),
    }
