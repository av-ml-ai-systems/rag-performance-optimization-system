# Module: test_streaming_integration
# Path: tests/integration/test_streaming_integration.py
# Purpose: Integration tests for RAG pipeline streaming execution and TTFT.
# Description: Verifies live TTFT capture (<2.5s target vs. ~64s baseline) and
# confirms streamed chunk accumulation produces grounded, complete answers.

from __future__ import annotations

import pytest

from rag_performance.answer_generator import AnswerGenerator
from rag_performance.context_builder import ContextBuilder
from rag_performance.embeddings import OllamaEmbeddingProvider
from rag_performance.prompt_builder import PromptBuilder
from rag_performance.rag_pipeline import RAGPipeline
from rag_performance.retriever import Retriever
from rag_performance.vector_store import VectorStore


@pytest.mark.integration
def test_streaming_measures_ttft_and_accumulates_output() -> None:
    """Verify live TTFT is <2.5s and streamed accumulation produces answer."""
    embedding_provider = OllamaEmbeddingProvider(model="nomic-embed-text:latest")
    vector_store = VectorStore(
        embedding_provider=embedding_provider,
        collection_name="rag_knowledge_base",
        persist_directory="data/chroma_db",
    )
    pipeline = RAGPipeline(
        retriever=Retriever(vector_store=vector_store, k=4),
        context_builder=ContextBuilder(),
        prompt_builder=PromptBuilder(),
        answer_generator=AnswerGenerator(
            model="llama3.2:3b",
            temperature=0.0,
            stream=True,
        ),
    )

    question = "What is the standard working schedule?"

    # Single Streaming Run
    stream = pipeline.query_stream(question, request_id="stream-exp-live-001")
    chunks = list(stream)
    streamed_answer = "".join(chunks).strip()
    telemetry = pipeline.last_telemetry

    # 1. Output Validation (Bullet 3)
    assert isinstance(streamed_answer, str)
    assert len(streamed_answer) > 50
    assert len(chunks) > 1
    assert "working schedule" in streamed_answer.lower()

    # 2. TTFT Performance Target (Bullet 2: < 2.5s vs. ~64s baseline)
    assert telemetry is not None
    assert telemetry.llm.ttft_ms is not None
    assert telemetry.llm.ttft_ms < 2500.0
    assert telemetry.llm.ttft_ms > 0.0
    assert telemetry.total_latency_ms >= telemetry.llm.ttft_ms

    print(f"\n[EXP-02 Result] Live TTFT: {telemetry.llm.ttft_ms:.2f} ms")
    print(f"[EXP-02 Result] Total Latency: {telemetry.total_latency_ms:.2f} ms")
    print(f"[EXP-02 Result] Chunks: {len(chunks)}")
