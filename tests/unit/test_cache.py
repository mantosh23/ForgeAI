"""T0-6: Tests for disk response cache hit/miss, bypass, and key isolation."""

from __future__ import annotations

from pathlib import Path

from forgeai.cache import DiskCache


def test_cache_hit_miss_and_model_isolation(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")
    key_a = cache.make_key(model="gemini-a", prompt="Hello", temperature=0.0)
    key_b = cache.make_key(model="gemini-b", prompt="Hello", temperature=0.0)
    key_t = cache.make_key(model="gemini-a", prompt="Hello", temperature=0.5)

    assert key_a != key_b
    assert key_a != key_t
    assert cache.get(key_a) is None

    cache.set(key_a, {"text": "world"})
    assert cache.get(key_a) == {"text": "world"}
    assert cache.get(key_b) is None


def test_cache_bypass_returns_none(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")
    key = cache.make_key(model="m1", prompt="p1")
    cache.set(key, {"text": "cached"})
    assert cache.get(key, bypass=False) == {"text": "cached"}
    assert cache.get(key, bypass=True) is None


def test_cache_handles_non_dict_and_corrupt_json(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")
    key_list = cache.make_key(model="m1", prompt="list")
    key_bad = cache.make_key(model="m1", prompt="bad")
    (tmp_path / "cache" / f"{key_list}.json").write_text("[1, 2, 3]", encoding="utf-8")
    (tmp_path / "cache" / f"{key_bad}.json").write_text("{corrupt", encoding="utf-8")
    assert cache.get(key_list) is None
    assert cache.get(key_bad) is None

