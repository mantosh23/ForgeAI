"""Keyless Open-Meteo geocoding and current weather tool with strict timeout handling."""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def get_weather(
    location: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch current weather for a city or place name via Open-Meteo."""
    loc = location.strip()
    if not loc:
        return {"ok": False, "error": "Location must be non-empty."}

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        geo_resp = http.get(
            GEOCODE_URL,
            params={"name": loc, "count": 1, "language": "en", "format": "json"},
            timeout=timeout,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        if not isinstance(geo_data, dict):
            return {"ok": False, "error": "Unexpected geocoding payload format."}
        results = geo_data.get("results") or []
        if not results or not isinstance(results[0], dict):
            return {"ok": False, "error": f"Location not found: '{loc}'."}

        first = results[0]
        lat = first["latitude"]
        lon = first["longitude"]
        resolved_name = ", ".join(
            p for p in [first.get("name"), first.get("country")] if p
        )

        wx_resp = http.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m,weather_code,relative_humidity_2m",
            },
            timeout=timeout,
        )
        wx_resp.raise_for_status()
        wx_data = wx_resp.json()
        if not isinstance(wx_data, dict):
            return {"ok": False, "error": "Unexpected weather payload format."}
        current = wx_data.get("current") or {}
        units = wx_data.get("current_units") or {}
        if not isinstance(current, dict) or "temperature_2m" not in current:
            return {"ok": False, "error": "Weather response missing temperature data."}

        return {
            "ok": True,
            "location": resolved_name or loc,
            "latitude": lat,
            "longitude": lon,
            "temperature": current.get("temperature_2m"),
            "temperature_unit": units.get("temperature_2m", "°C"),
            "wind_speed": current.get("wind_speed_10m"),
            "wind_speed_unit": units.get("wind_speed_10m", "km/h"),
            "humidity": current.get("relative_humidity_2m"),
            "weather_code": current.get("weather_code"),
        }
    except httpx.TimeoutException:
        return {"ok": False, "error": f"Weather API timeout after {timeout}s."}
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Weather lookup failed for %s: %s", loc, exc)
        return {"ok": False, "error": f"Weather lookup failed: {exc}"}
    finally:
        if owns_client:
            http.close()
