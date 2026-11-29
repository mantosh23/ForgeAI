"""Phase 21.0 tool-intent benchmark tests (strict tuning vs held-out split)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from forgeai.config import TOOL_INTENT_LEXICONS, text_matches_lexicon

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "tool_intent_benchmark.json"
TOOLS = ("calculator", "csv_lookup", "weather", "current_date")


def score_tool_intent_split(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute per-tool TP/FP/FN/TN, precision, and recall over a benchmark split."""
    stats: dict[str, dict[str, Any]] = {}
    for tool in TOOLS:
        phrases = TOOL_INTENT_LEXICONS[tool]
        tp = fp = fn = tn = 0
        fp_ids: list[str] = []
        fn_ids: list[str] = []
        for item in items:
            gold = tool in item.get("expected", [])
            pred = text_matches_lexicon(item["text"], phrases)
            if pred and gold:
                tp += 1
            elif pred and not gold:
                fp += 1
                fp_ids.append(item["id"])
            elif not pred and gold:
                fn += 1
                fn_ids.append(item["id"])
            else:
                tn += 1
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        stats[tool] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "fp_ids": fp_ids,
            "fn_ids": fn_ids,
        }
    return stats


def test_t21_0_tool_intent_tuning_and_held_out_benchmark() -> None:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    tuning = payload["tuning"]
    held_out = payload["held_out"]
    assert len(tuning) >= 20
    assert len(held_out) >= 8

    # Ensure zero textual overlap between tuning and held_out snippets
    tun_texts = {" ".join(x["text"].lower().split()) for x in tuning}
    ho_texts = {" ".join(x["text"].lower().split()) for x in held_out}
    assert tun_texts.isdisjoint(ho_texts)

    tun_stats = score_tool_intent_split(tuning)
    ho_stats = score_tool_intent_split(held_out)
    for tool in TOOLS:
        assert tun_stats[tool]["precision"] >= 0.90, f"Tuning precision low for {tool}: {tun_stats[tool]}"
        assert tun_stats[tool]["recall"] >= 0.90, f"Tuning recall low for {tool}: {tun_stats[tool]}"
        assert ho_stats[tool]["precision"] >= 0.90, f"Held-out precision low for {tool}: {ho_stats[tool]}"
        assert ho_stats[tool]["recall"] >= 0.90, f"Held-out recall low for {tool}: {ho_stats[tool]}"
