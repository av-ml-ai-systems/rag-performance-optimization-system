# Module: context_builder
# Path: src/rag_performance/context_builder.py
# Purpose: Build structured context from retrieved document chunks.
# Description: Combines document content with source metadata, with optional
# per-chunk character budgeting to optimize prompt prefill token consumption.

from __future__ import annotations

from langchain_core.documents import Document

from rag_performance.logging import get_logger

logger = get_logger(__name__)


class ContextBuilder:
    """Build context from retrieved documents with optional token budgeting."""

    def __init__(self, max_chars_per_chunk: int | None = None) -> None:
        """Initialize context builder with optional chunk character budget."""
        if max_chars_per_chunk is not None and max_chars_per_chunk <= 0:
            raise ValueError(
                "max_chars_per_chunk must be greater than zero if specified."
            )
        self._max_chars_per_chunk = max_chars_per_chunk
        self._last_chunks_used: int = 0

    @property
    def max_chars_per_chunk(self) -> int | None:
        """Return the maximum allowed characters per chunk, or None."""
        return self._max_chars_per_chunk

    @property
    def last_chunks_used(self) -> int:
        """Return number of chunks used in the most recent build."""
        return self._last_chunks_used

    def build(self, documents: list[Document]) -> str:
        """Format documents into a context string with source attribution."""
        if not documents:
            self._last_chunks_used = 0
            logger.warning("No documents provided for context construction")
            return ""

        context_sections: list[str] = []

        for index, document in enumerate(documents, start=1):
            source = document.metadata.get("source", "Unknown source")
            content = document.page_content.strip()

            if not content:
                logger.debug("Skipped empty chunk at index %d", index)
                continue

            if self._max_chars_per_chunk is not None:
                content = content[: self._max_chars_per_chunk].strip()

            context_sections.append(f"[Document {index} | Source: {source}]\n{content}")

        self._last_chunks_used = len(context_sections)
        context_result = "\n\n".join(context_sections)

        logger.info(
            "Context construction completed "
            "(chunks_used=%d, context_size_chars=%d, max_chunk_budget=%s)",
            self._last_chunks_used,
            len(context_result),
            self._max_chars_per_chunk,
        )

        return context_result
