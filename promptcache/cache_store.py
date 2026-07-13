"""In-memory simulated KV-cache store, indexed by the prefix hash produced
by `hasher.hash_prefix()`. A lookup is a hit if that exact hash was
written before and hasn't expired; otherwise it's a miss and the caller
is expected to write it.
"""

import time
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class CacheEntry:
    token_count: int
    written_at: float
    ttl_seconds: float


class KVCacheStore:
    def __init__(self) -> None:
        self._entries: Dict[str, CacheEntry] = {}

    def lookup(self, prefix_hash: str, now: Optional[float] = None) -> bool:
        """Returns True on a cache hit (entry exists and hasn't expired)."""
        now = time.time() if now is None else now
        entry = self._entries.get(prefix_hash)
        if entry is None:
            return False
        if now - entry.written_at > entry.ttl_seconds:
            del self._entries[prefix_hash]
            return False
        return True

    def write(self, prefix_hash: str, token_count: int, ttl_seconds: float = 300.0,
              now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        self._entries[prefix_hash] = CacheEntry(token_count=token_count, written_at=now, ttl_seconds=ttl_seconds)

    def touch_ttl(self, prefix_hash: str, now: Optional[float] = None) -> None:
        """Reading an entry resets its TTL - 'each access resets the TTL
        to keep the cache warm.'"""
        now = time.time() if now is None else now
        entry = self._entries.get(prefix_hash)
        if entry is not None:
            entry.written_at = now

    def size(self) -> int:
        return len(self._entries)
