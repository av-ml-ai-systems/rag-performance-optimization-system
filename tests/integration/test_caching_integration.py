# Module: test_caching_integration
# Path: tests/integration/test_caching_integration.py
# Purpose: Integration tests for response caching in the RAG pipeline.
# Description: Verifies live cache miss delegation, cache hit acceleration
# (<10ms target), token elimination (0 tokens), and telemetry accuracy.

from __future__ import annotations

import pytest

from rag_performance.answer_generator import AnswerGenerator
from rag_performance.caching import InMemoryResponseCache
from rag_performance.context_builder import ContextBuilder
from rag_performance.embeddings import OllamaEmbeddingProvider
from rag_performance.prompt_builder import PromptBuilder
from rag_performance.rag_pipeline import RAGPipeline
from rag_performance.retriever import Retriever
from rag_performance.vector_store import VectorStore


@pytest.mark.integration
def test_response_caching_hit_performance_and_token_elimination() -> None:
    """Verify cache hit latency is under 10ms and consumes zero tokens."""
    embedding_provider = OllamaEmbeddingProvider(model="nomic-embed-text:latest")
    vector_store = VectorStore(
        embedding_provider=embedding_provider,
        collection_name="rag_knowledge_base",
        persist_directory="data/chroma_db",
    )
    cache = InMemoryResponseCache()
    pipeline = RAGPipeline(
        retriever=Retriever(vector_store=vector_store, k=4),
        context_builder=ContextBuilder(),
        prompt_builder=PromptBuilder(),
        answer_generator=AnswerGenerator(model="llama3.2:3b"),
        cache=cache,
    )

    question = "What benefits are available to employees, and who is eligible?"

    # --- Run 1: Cache Miss ---
    answer_miss = pipeline.query(question, request_id="cache-exp-miss-001")
    telemetry_miss = pipeline.last_telemetry

    assert isinstance(answer_miss, str)
    assert answer_miss.strip() != ""
    assert telemetry_miss is not None
    assert telemetry_miss.cache.hit is False
    assert telemetry_miss.cache.status == "miss"
    assert telemetry_miss.cache.lookup_latency_ms < 10.0
    assert telemetry_miss.llm.total_tokens is not None
    assert telemetry_miss.llm.total_tokens > 0
    assert telemetry_miss.total_latency_ms > 1000.0  # Real LLM call

    # --- Run 2: Cache Hit (Semantically Identical with Casing/Punctuation) ---
    variant_query = "  what benefits are available to employees, and who is eligible?  "
    answer_hit = pipeline.query(variant_query, request_id="cache-exp-hit-002")
    telemetry_hit = pipeline.last_telemetry

    assert answer_hit == answer_miss
    assert telemetry_hit is not None
    assert telemetry_hit.cache.hit is True
    assert telemetry_hit.cache.status == "hit"

    # Performance Validation: Target < 10 ms (Baseline was ~64,000 ms)
    assert telemetry_hit.cache.lookup_latency_ms < 10.0
    assert telemetry_hit.total_latency_ms < 10.0

    # Resource Validation: Target 0 Tokens (Baseline was ~1,111 tokens)
    assert telemetry_hit.llm.total_tokens is None
    assert telemetry_hit.retrieval.latency_ms == 0.0
    assert telemetry_hit.llm.latency_ms == 0.0
