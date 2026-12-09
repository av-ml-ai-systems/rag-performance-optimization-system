# Module: test_caching
# Path: tests/unit/test_caching.py
# Purpose: Unit tests for modular response caching and key normalization.
# Description: Validates ResponseCache protocol satisfaction, canonical query
# normalization, hash consistency, TTL expiration, capacity eviction, and clear.

from __future__ import annotations

import time

import pytest

from rag_performance.caching import (
    CacheKeyNormalizer,
    InMemoryResponseCache,
    ResponseCache,
)


def test_in_memory_cache_satisfies_protocol() -> None:
    """Verify InMemoryResponseCache implements ResponseCache structurally."""
    cache = InMemoryResponseCache()
    assert isinstance(cache, ResponseCache)


def test_cache_key_normalizer_normalizes_text() -> None:
    """Verify whitespace, lowercasing, and trailing punctuation removal."""
    normalizer = CacheKeyNormalizer()

    query_1 = "  What is RAG?  "
    query_2 = "what   is rag?!."
    query_3 = "WHAT IS RAG"

    assert normalizer.normalize(query_1) == "what is rag"
    assert normalizer.normalize(query_2) == "what is rag"
    assert normalizer.normalize(query_3) == "what is rag"


def test_cache_key_normalizer_computes_deterministic_hashes() -> None:
    """Verify identical canonical queries generate identical SHA-256 keys."""
    normalizer = CacheKeyNormalizer()

    key_1 = normalizer.compute_key("What are the employee benefits?")
    key_2 = normalizer.compute_key("  what are the employee benefits  ")
    key_3 = normalizer.compute_key("Different question entirely?")

    assert key_1 == key_2
    assert key_1 != key_3
    assert len(key_1) == 64


def test_cache_initialization_validates_parameters() -> None:
    """Reject non-positive TTL or non-positive max_size upon creation."""
    with pytest.raises(ValueError, match="ttl_seconds must be positive"):
        InMemoryResponseCache(ttl_seconds=0.0)

    with pytest.raises(ValueError, match="ttl_seconds must be positive"):
        InMemoryResponseCache(ttl_seconds=-10.0)

    with pytest.raises(ValueError, match="max_size must be greater than zero"):
        InMemoryResponseCache(max_size=0)


def test_cache_ignores_empty_and_blank_strings() -> None:
    """Ignore lookups and insertions for empty or blank query strings."""
    cache = InMemoryResponseCache()

    assert cache.get("") is None
    assert cache.get("   ") is None

    cache.set("", "Answer")
    cache.set("Query", "")
    assert cache.size == 0


def test_cache_set_and_get_hit() -> None:
    """Store response and retrieve it via semantically identical query."""
    cache = InMemoryResponseCache()

    cache.set("What is RAG?", "RAG combines retrieval with generation.")

    # Hit using different casing and punctuation
    result = cache.get("  what is rag!  ")
    assert result == "RAG combines retrieval with generation."
    assert cache.size == 1


def test_cache_get_miss_returns_none() -> None:
    """Return None when requested query is not present in cache."""
    cache = InMemoryResponseCache()
    cache.set("Question A", "Answer A")

    assert cache.get("Question B") is None


def test_cache_evicts_expired_entry_on_ttl() -> None:
    """Evict entry and return None when its TTL duration has elapsed."""
    cache = InMemoryResponseCache(ttl_seconds=0.05)
    cache.set("Expiring query", "Expiring answer")

    # Immediate access succeeds
    assert cache.get("Expiring query") == "Expiring answer"
    assert cache.size == 1

    # Wait for expiration
    time.sleep(0.06)

    # Next access detects expiration, deletes entry, and returns None
    assert cache.get("Expiring query") is None
    assert cache.size == 0


def test_cache_evicts_oldest_when_at_capacity() -> None:
    """Evict oldest entry when capacity limit is reached."""
    cache = InMemoryResponseCache(max_size=2)

    cache.set("Query 1", "Answer 1")
    cache.set("Query 2", "Answer 2")
    assert cache.size == 2

    # Inserting 3rd item should evict Query 1
    cache.set("Query 3", "Answer 3")
    assert cache.size == 2

    assert cache.get("Query 1") is None
    assert cache.get("Query 2") == "Answer 2"
    assert cache.get("Query 3") == "Answer 3"


def test_cache_clear_removes_all_entries() -> None:
    """Remove all stored entries and reset cache size to zero."""
    cache = InMemoryResponseCache()
    cache.set("Q1", "A1")
    cache.set("Q2", "A2")
    assert cache.size == 2

    cache.clear()
    assert cache.size == 0
    assert cache.get("Q1") is None
    assert cache.get("Q2") is None
