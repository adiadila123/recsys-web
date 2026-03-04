from __future__ import annotations

import time
from threading import Lock
from typing import Any, Hashable


class TTLCache:
    """Simple in-memory TTL cache."""

    def __init__(self, ttl_seconds: int, max_entries: int = 10_000) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = Lock()
        self._store: dict[Hashable, tuple[float, Any]] = {}

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._store)

    def _purge_expired_unlocked(self, now: float) -> None:
        expired_keys = [key for key, (expiry, _) in self._store.items() if expiry <= now]
        for key in expired_keys:
            self._store.pop(key, None)

    def get(self, key: Hashable) -> Any | None:
        now = time.time()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expiry, value = entry
            if expiry <= now:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: Hashable, value: Any) -> None:
        now = time.time()
        expiry = now + self.ttl_seconds
        with self._lock:
            self._purge_expired_unlocked(now)
            if len(self._store) >= self.max_entries:
                # Evict the entry expiring first.
                oldest_key = min(self._store.items(), key=lambda kv: kv[1][0])[0]
                self._store.pop(oldest_key, None)
            self._store[key] = (expiry, value)
