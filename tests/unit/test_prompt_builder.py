# Module: test_prompt_builder
# Path: tests/unit/test_prompt_builder.py
# Purpose: Test prompt construction behavior independently of LLM.
# Description: Verify input validation, grounding instructions,
# and concise/baseline formatting.

from __future__ import annotations

import pytest

from rag_performance.prompt_builder import PromptBuilder


def test_build_rejects_empty_query() -> None:
    """Reject empty or blank queries before building prompt."""
    builder = PromptBuilder()

    with pytest.raises(ValueError, match="query must not be empty"):
        builder.build(query="", context="Some context.")

    with pytest.raises(ValueError, match="query must not be empty"):
        builder.build(query="   ", context="Some context.")


def test_build_accepts_empty_context_for_refusal() -> None:
    """Accept empty or blank context to allow out-of-corpus refusals."""
    builder = PromptBuilder(concise=True)

    prompt_empty = builder.build(query="What is the revenue?", context="")
    assert "No context available." in prompt_empty

    prompt_blank = builder.build(query="What is the revenue?", context="   ")
    assert "No context available." in prompt_blank


def test_build_includes_grounding_instructions() -> None:
    """Verify the prompt instructs the model to ground its answer."""
    builder = PromptBuilder(concise=True)
    result = builder.build(
        query="What is RAG?",
        context="RAG combines retrieval with generation.",
    )

    assert "provided context" in result
    assert "Do not invent facts" in result
    assert "state so clearly" in result