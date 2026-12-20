# Module: retriever
# Path: src/rag_performance/retriever.py
# Purpose: Retrieve relevant document chunks for user queries.
# Description: Coordinate document retrieval through an injected VectorStore,
# supporting defaults and optional per-query k and distance overrides.

from __future__ import annotations

from langchain_core.documents import Document

from rag_performance.logging import get_logger
from rag_performance.vector_store import VectorStore

logger = get_logger(__name__)


class Retriever:
    """Retrieve relevant documents from a vector store."""

    def __init__(
        self,
        vector_store: VectorStore,
        k: int = 4,
        max_distance: float | None = None,
    ) -> None:
        """Initialize retriever with vector store, limit, and threshold."""
        if k < 1:
            raise ValueError("k must be greater than or equal to 1.")

        if max_distance is not None and max_distance <= 0.0:
            raise ValueError("max_distance must be greater than zero if specified.")

        self._vector_store = vector_store
        self._k = k
        self._max_distance = max_distance

    @property
    def k(self) -> int:
        """Return the default configured retrieval limit k."""
        return self._k

    @property
    def max_distance(self) -> float | None:
        """Return the default configured maximum distance threshold."""
        return self._max_distance

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        max_distance: float | None = None,
    ) -> list[Document]:
        """Return most relevant documents with optional k and distance."""
        if not query.strip():
            logger.warning("Retrieval rejected: query must not be empty")
            raise ValueError("query must not be empty.")

        effective_k = self._k if k is None else k
        if effective_k < 1:
            logger.warning("Retrieval rejected: k must be >= 1")
            raise ValueError("k must be greater than or equal to 1.")

        effective_max_dist = (
            self._max_distance if max_distance is None else max_distance
        )
        if effective_max_dist is not None and effective_max_dist <= 0.0:
            logger.warning("Retrieval rejected: max_distance must be > 0")
            raise ValueError("max_distance must be greater than zero if specified.")

        logger.debug(
            "Executing similarity search (k=%d, max_dist=%s)",
            effective_k,
            effective_max_dist,
        )

        if effective_max_dist is not None:
            documents = self._vector_store.similarity_search(
                query=query,
                k=effective_k,
                max_distance=effective_max_dist,
            )
        else:
            documents = self._vector_store.similarity_search(
                query=query,
                k=effective_k,
            )

        logger.info(
            "Vector search completed (documents_retrieved=%d, k=%d, max_dist=%s)",
            len(documents),
            effective_k,
            effective_max_dist,
        )

        return documents
