"""Thread-safe disk response cache keyed by SHA-256 of request parameters."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class DiskCache:
    """Simple JSON file cache on disk with atomic writes and bypass support."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        self._lock = threading.Lock()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(**parts: Any) -> str:
        """Compute deterministic SHA-256 cache key from request inputs."""
        canonical = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str, *, bypass: bool = False) -> Any | None:
        """Retrieve a cached payload, or None on miss, bypass, or corruption."""
        if bypass:
            return None
        path = self._entry_path(key)
        with self._lock:
            if not path.exists():
                return None
            try:
                raw = path.read_text(encoding="utf-8")
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    logger.warning("Ignoring non-object cache entry %s", path.name)
                    return None
                return payload.get("value")
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Ignoring corrupt cache entry %s: %s", path.name, exc)
                return None

    def set(self, key: str, value: Any) -> None:
        """Persist a JSON-serializable payload atomically to disk."""
        path = self._entry_path(key)
        encoded = json.dumps({"key": key, "value": value}, ensure_ascii=False, indent=2)
        with self._lock:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".tmp_cache_", suffix=".json", dir=str(self.cache_dir)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(encoded)
                os.replace(tmp_name, path)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
