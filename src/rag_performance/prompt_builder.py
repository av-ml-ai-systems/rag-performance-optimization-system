# Module: prompt_builder
# Path: src/rag_performance/prompt_builder.py
# Purpose: Construct prompts for retrieval-augmented generation.
# Description: Build context-grounded prompts that encourage direct,
# complete, relevant, and concise answers without conversational filler.

from __future__ import annotations

from rag_performance.logging import get_logger

logger = get_logger(__name__)


class PromptBuilder:
    """Build prompts that ground answers in retrieved context."""

    def __init__(self, concise: bool = True) -> None:
        """Initialize PromptBuilder with concise or baseline strategy."""
        self._concise = concise

    @property
    def concise(self) -> bool:
        """Return whether concise prompt formatting is enabled."""
        return self._concise

    def build(self, query: str, context: str) -> str:
        """Construct a prompt from a user query and context."""
        if not query.strip():
            logger.warning(
                "Prompt construction rejected: query must not be empty"
            )
            raise ValueError("query must not be empty.")

        # Allow empty context for out-of-corpus refusal handling
        safe_context = context.strip() if context.strip() else "No context available."

        if self._concise:
            prompt = self._build_concise(query.strip(), safe_context)
        else:
            prompt = self._build_baseline(query.strip(), safe_context)

        logger.info(
            "Prompt construction completed (prompt_size_chars=%d, "
            "concise=%s)",
            len(prompt),
            self._concise,
        )

        return prompt

    @staticmethod
    def _build_concise(query: str, context: str) -> str:
        """Construct streamlined prompt focused on brevity and facts."""
        return (
            "Answer the question concisely using ONLY the provided context. "
            "Do not include conversational filler or pleasantries.\n"
            "Rules:\n"
            "- State the direct answer first.\n"
            "- Cover all material requirements; use a numbered list for "
            "multiple conditions.\n"
            "- Distinguish mandatory rules from recommendations.\n"
            "- Do not invent facts or make assumptions.\n"
            "- If the context does not contain enough information, "
            "state so clearly.\n"
            "- Cite the source document.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{query}\n\n"
            "Answer:"
        )

    @staticmethod
    def _build_baseline(query: str, context: str) -> str:
        """Construct original baseline prompt template."""
        return (
            "You are a helpful assistant that answers questions using "
            "the provided context.\n"
            "Follow these instructions:\n"
            "- Answer the exact question directly before providing "
            "additional details.\n"
            "- Cover all material requirements needed to answer the "
            "question; do not stop after mentioning only one requirement.\n"
            "- For questions involving multiple requirements, steps, "
            "or conditions, use a numbered list or checklist.\n"
            "- Include only details relevant to the question; avoid "
            "unnecessary information from other parts of the context.\n"
            "- Distinguish mandatory rules from recommendations and "
            "conditional requirements.\n"
            "- Base your answer only on the provided context.\n"
            "- Do not invent facts or make unsupported assumptions.\n"
            "- If the context does not contain enough information "
            "to answer the question, say so clearly.\n"
            "- Identify relevant sources when source information "
            "is provided.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{query}\n\n"
            "Answer:"
        )