# Module: dependencies
# Path: src/rag_performance/api/dependencies.py
# Purpose: Dependency injection providers for FastAPI endpoints.
# Description: Instantiates and caches singleton RAG components, stores,
# and pipeline instances using lru_cache for efficient request handling.

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from rag_performance.answer_generator import AnswerGenerator
from rag_performance.caching import InMemoryResponseCache, ResponseCache
from rag_performance.context_builder import ContextBuilder
from rag_performance.embedding_provider import EmbeddingProvider
from rag_performance.embeddings import OllamaEmbeddingProvider
from rag_performance.metrics_collector import MetricsCollector
from rag_performance.metrics_store import JsonlMetricsStore, MetricsRepository
from rag_performance.prompt_builder import PromptBuilder
from rag_performance.rag_pipeline import RAGPipeline
from rag_performance.retriever import Retriever
from rag_performance.vector_store import VectorStore

DEFAULT_API_METRICS_PATH = Path("data/telemetry/api_metrics.jsonl")
DEFAULT_HISTORICAL_METRICS_PATH = Path(
    "data/telemetry/optimized_retrieval_metrics.jsonl"
)


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """Provide singleton Ollama embedding provider."""
    return OllamaEmbeddingProvider(model="nomic-embed-text:latest")


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Provide singleton ChromaDB vector store."""
    return VectorStore(
        embedding_provider=get_embedding_provider(),
        collection_name="rag_knowledge_base",
        persist_directory="data/chroma_db",
    )


@lru_cache(maxsize=1)
def get_response_cache() -> ResponseCache:
    """Provide singleton in-memory response cache."""
    return InMemoryResponseCache()


@lru_cache(maxsize=1)
def get_metrics_repository() -> MetricsRepository:
    """Provide singleton JSONL metrics repository using stored telemetry."""
    target_path = (
        DEFAULT_API_METRICS_PATH
        if DEFAULT_API_METRICS_PATH.exists()
        else DEFAULT_HISTORICAL_METRICS_PATH
    )
    return JsonlMetricsStore(file_path=target_path)


@lru_cache(maxsize=1)
def get_metrics_collector() -> MetricsCollector:
    """Provide singleton metrics collector."""
    return MetricsCollector(store=get_metrics_repository())


def get_retriever() -> Retriever:
    """Provide configured retriever instance (k=4)."""
    return Retriever(vector_store=get_vector_store(), k=4)


def get_context_builder() -> ContextBuilder:
    """Provide configured context builder with chunk budgeting (550 chars)."""
    return ContextBuilder(max_chars_per_chunk=550)


def get_prompt_builder() -> PromptBuilder:
    """Provide configured prompt builder with concise instructions."""
    return PromptBuilder(concise=True)


def get_answer_generator() -> AnswerGenerator:
    """Provide configured answer generator (llama3.2:3b, temp=0.0)."""
    return AnswerGenerator(model="llama3.2:3b", temperature=0.0, stream=True)


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """Provide fully optimized RAGPipeline singleton with dependency injection."""
    return RAGPipeline(
        retriever=get_retriever(),
        context_builder=get_context_builder(),
        prompt_builder=get_prompt_builder(),
        answer_generator=get_answer_generator(),
        cache=get_response_cache(),
        max_distance=0.60,
    )
