# Module: caching
# Path: src/rag_performance/caching.py
# Purpose: Modular response caching for repeated RAG queries.
# Description: Defines the ResponseCache protocol, canonical query key
# normalization, and an in-memory TTL-aware cache implementation.

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from rag_performance.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class ResponseCache(Protocol):
    """Structural protocol for RAG response caching."""

    def get(self, query: str) -> str | None:
        """Retrieve a cached answer for a query, or None if missed."""
        ...

    def set(self, query: str, answer: str) -> None:
        """Store an answer associated with a query."""
        ...

    def clear(self) -> None:
        """Evict all cached entries."""
        ...


class CacheKeyNormalizer:
    """Normalize query text and compute canonical cache keys."""

    @staticmethod
    def normalize(query: str) -> str:
        """Produce a canonical normalized representation of a query."""
        normalized = query.strip().lower()
        while normalized and normalized[-1] in "?!.":
            normalized = normalized[:-1].strip()
        return " ".join(normalized.split())

    @classmethod
    def compute_key(cls, query: str) -> str:
        """Compute a deterministic SHA-256 hash for a normalized query."""
        canonical = cls.normalize(query)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class _CacheEntry:
    """Internal entry holding cached answer text and insertion timestamp."""

    answer: str
    created_at: float


class InMemoryResponseCache:
    """Thread-safe in-memory cache satisfying the ResponseCache protocol."""

    def __init__(
        self,
        ttl_seconds: float | None = None,
        max_size: int = 1000,
        normalizer: CacheKeyNormalizer | None = None,
    ) -> None:
        """Initialize in-memory cache with optional TTL and capacity limit."""
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive if specified.")
        if max_size <= 0:
            raise ValueError("max_size must be greater than zero.")

        self._ttl_seconds = ttl_seconds
        self._max_size = max_size
        self._normalizer = normalizer or CacheKeyNormalizer()
        self._store: dict[str, _CacheEntry] = {}

    @property
    def size(self) -> int:
        """Return the number of active entries currently in cache."""
        return len(self._store)

    def get(self, query: str) -> str | None:
        """Retrieve cached response if present and not expired."""
        if not query.strip():
            return None

        key = self._normalizer.compute_key(query)
        entry = self._store.get(key)
        if entry is None:
            logger.debug("Cache miss for normalized key (key=%s)", key[:8])
            return None

        if self._ttl_seconds is not None:
            age = time.time() - entry.created_at
            if age > self._ttl_seconds:
                logger.debug(
                    "Evicted expired cache entry (key=%s, age_s=%.1f)",
                    key[:8],
                    age,
                )
                del self._store[key]
                return None

        logger.debug("Cache hit for normalized key (key=%s)", key[:8])
        return entry.answer

    def set(self, query: str, answer: str) -> None:
        """Store response in cache, evicting oldest entry if at capacity."""
        if not query.strip() or not answer.strip():
            return

        key = self._normalizer.compute_key(query)
        if len(self._store) >= self._max_size and key not in self._store:
            oldest_key = next(iter(self._store))
            del self._store[oldest_key]
            logger.debug("Evicted oldest entry to respect max_size")

        self._store[key] = _CacheEntry(
            answer=answer.strip(),
            created_at=time.time(),
        )
        logger.debug("Cached response for key (key=%s)", key[:8])

    def clear(self) -> None:
        """Remove all entries from the cache."""
        self._store.clear()
        logger.info("Cleared in-memory response cache")
