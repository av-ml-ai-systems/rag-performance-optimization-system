# Module: retriever
# Path: src/rag_performance/retriever.py
# Purpose: Retrieve relevant document chunks for user queries.
# Description: Coordinate document retrieval through an injected VectorStore,
# supporting instance-level defaults and optional per-query k overrides.

from __future__ import annotations

from langchain_core.documents import (
    Document,  # pyright: ignore[reportMissingImports]
)

from rag_performance.logging import get_logger
from rag_performance.vector_store import VectorStore

logger = get_logger(__name__)


class Retriever:
    """Retrieve relevant documents from a vector store."""

    def __init__(
        self,
        vector_store: VectorStore,
        k: int = 4,
    ) -> None:
        """Initialize the retriever with a vector store and default limit."""
        if k < 1:
            raise ValueError("k must be greater than or equal to 1.")

        self._vector_store = vector_store
        self._k = k

    @property
    def k(self) -> int:
        """Return the default configured retrieval limit k."""
        return self._k

    def retrieve(self, query: str, k: int | None = None) -> list[Document]:
        """Return the most relevant documents for a query with optional k."""
        if not query.strip():
            logger.warning("Retrieval rejected: query must not be empty")
            raise ValueError("query must not be empty.")

        effective_k = self._k if k is None else k
        if effective_k < 1:
            logger.warning("Retrieval rejected: k must be >= 1")
            raise ValueError("k must be greater than or equal to 1.")

        logger.debug("Executing similarity search (k=%d)", effective_k)

        documents = self._vector_store.similarity_search(
            query=query,
            k=effective_k,
        )

        logger.info(
            "Vector search completed (documents_retrieved=%d, k=%d)",
            len(documents),
            effective_k,
        )

        return documents
