"""T1-5..T1-9: Spec tests for tools (calculator, csv_lookup, weather, current_date) & registry."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import httpx
import pytest

from forgeai.tools.calculator import calculate
from forgeai.tools.csv_lookup import csv_lookup
from forgeai.tools.current_date import get_current_date
from forgeai.tools.registry import build_default_registry, describe_registry
from forgeai.tools.weather import get_weather


def test_t15_calculator_arithmetic_percentages_and_safety() -> None:
    res = calculate("(200 + 50) * 2")
    assert res["ok"] is True
    assert res["result"] == pytest.approx(500.0)

    pct = calculate("15% of 200")
    assert pct["ok"] is True
    assert pct["result"] == pytest.approx(30.0)

    pct2 = calculate("200 * 10%")
    assert pct2["ok"] is True
    assert pct2["result"] == pytest.approx(20.0)

    div_zero = calculate("10 / 0")
    assert div_zero["ok"] is False
    assert "zero" in div_zero["error"].lower()

    for bad_expr in (
        "__import__('os').system('ls')",
        "(1).__class__.__mro__",
        "open('/etc/passwd').read()",
        "lambda x: x",
        "2 ** 100000",
    ):
        rejected = calculate(bad_expr)
        assert rejected["ok"] is False
        assert "error" in rejected


def test_t16_csv_lookup_exact_partial_numeric_and_error_paths(
    fixtures_dir: Path,
) -> None:
    csv_path = fixtures_dir / "catalog_sample.csv"

    exact = csv_lookup(
        csv_paths=[csv_path], column="item_id", value="OPT-101", mode="exact"
    )
    assert exact["ok"] is True
    assert len(exact["rows"]) == 1
    assert exact["rows"][0]["name"] == "Narrowband H-Alpha Filter 7nm"

    fuzzy = csv_lookup(
        csv_paths=[csv_path], column="name", value="Monochrome Sensor", mode="fuzzy"
    )
    assert fuzzy["ok"] is True
    assert any(r["item_id"] == "CAM-301" for r in fuzzy["rows"])

    numeric = csv_lookup(
        csv_paths=[csv_path], column="unit_price_usd", value="< 50", mode="numeric"
    )
    assert numeric["ok"] is True
    assert {r["item_id"] for r in numeric["rows"]} == {"CAB-401", "CAB-402"}

    missing_col = csv_lookup(
        csv_paths=[csv_path], column="nonexistent_col", value="abc", mode="exact"
    )
    assert missing_col["ok"] is False
    assert "nonexistent_col" in missing_col["error"]

    no_rows = csv_lookup(
        csv_paths=[csv_path], column="item_id", value="ZZZ-999", mode="exact"
    )
    assert no_rows["ok"] is True
    assert no_rows["rows"] == []


def test_t17_weather_mocked_happy_timeout_and_bad_response() -> None:
    def happy_handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": "Zurich",
                            "country": "Switzerland",
                            "latitude": 47.37,
                            "longitude": 8.54,
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "current": {
                    "temperature_2m": 12.4,
                    "wind_speed_10m": 9.1,
                    "weather_code": 2,
                },
                "current_units": {
                    "temperature_2m": "°C",
                    "wind_speed_10m": "km/h",
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(happy_handler))
    ok = get_weather("Zurich", client=client)
    assert ok["ok"] is True
    assert ok["location"] == "Zurich, Switzerland"
    assert ok["temperature"] == pytest.approx(12.4)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    timeout_client = httpx.Client(transport=httpx.MockTransport(timeout_handler))
    timed_out = get_weather("Zurich", client=timeout_client)
    assert timed_out["ok"] is False
    assert "timeout" in timed_out["error"].lower()

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    bad_client = httpx.Client(transport=httpx.MockTransport(bad_json_handler))
    bad = get_weather("Zurich", client=bad_client)
    assert bad["ok"] is False


def test_t18_current_date_fake_clock_and_timezone() -> None:
    fixed_utc = dt.datetime(2026, 6, 15, 22, 30, 0, tzinfo=dt.timezone.utc)
    res_utc = get_current_date(timezone_name="UTC", now_fn=lambda: fixed_utc)
    assert res_utc["ok"] is True
    assert res_utc["date"] == "2026-06-15"
    assert res_utc["timezone"] == "UTC"

    res_tokyo = get_current_date(timezone_name="Asia/Tokyo", now_fn=lambda: fixed_utc)
    assert res_tokyo["ok"] is True
    assert res_tokyo["date"] == "2026-06-16"  # +09:00 crosses midnight

    bad_tz = get_current_date(timezone_name="Mars/Olympus", now_fn=lambda: fixed_utc)
    assert bad_tz["ok"] is False
    assert "timezone" in bad_tz["error"].lower()


def test_t19_registry_metadata_and_stable_description(fixtures_dir: Path) -> None:
    registry = build_default_registry(docs_dir=fixtures_dir)
    names = set(registry.names())
    assert names == {"calculator", "csv_lookup", "weather", "current_date"}

    for name in names:
        spec = registry.get(name)
        assert spec.name == name
        assert spec.description.strip()
        assert spec.when_to_use.strip()
        assert spec.when_not_to_use.strip()
        assert isinstance(spec.args_schema, dict)
        assert callable(spec.func)

    desc1 = describe_registry(registry)
    desc2 = describe_registry(registry)
    assert desc1 == desc2
    for name in names:
        assert name in desc1


def test_registry_as_langchain_tools_and_edge_regressions(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    registry = build_default_registry(docs_dir=fixtures_dir)
    selected = registry.as_langchain_tools(["calculator", "csv_lookup"])
    assert [t.name for t in selected] == ["calculator", "csv_lookup"]

    calc_out = json.loads(selected[0].invoke({"expression": "15% of ((100 + 100) * 1)"}))
    assert calc_out["ok"] is True
    assert calc_out["result"] == pytest.approx(30.0)

    csv_out = json.loads(
        selected[1].invoke({"column": "item_id", "value": "OPT-102", "mode": "exact"})
    )
    assert csv_out["ok"] is True
    assert csv_out["count"] == 1

    with pytest.raises(KeyError):
        registry.as_langchain_tools(["unknown_tool"])

    # Calculator edge cases: nested/parenthesized % and modulo preserved and complex pow rejected
    assert calculate("(10 + 5)%")["result"] == pytest.approx(0.15)
    assert calculate("10 % 3")["result"] == pytest.approx(1.0)
    assert calculate("(-1) ** 0.5")["ok"] is False

    # Multiline quoted CSV cell in csv_lookup
    multiline_csv = tmp_path / "quoted.csv"
    multiline_csv.write_text('id,desc\nR1,"First line\nSecond line"\n', encoding="utf-8")
    ml_res = csv_lookup(csv_paths=[multiline_csv], column="id", value="R1", mode="exact")
    assert ml_res["ok"] is True
    assert "Second line" in ml_res["rows"][0]["desc"]

    # Non-dict JSON in weather handled gracefully
    list_json_client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=["unexpected"]))
    )
    wx_err = get_weather("Zurich", client=list_json_client)
    assert wx_err["ok"] is False

