# Module: schemas
# Path: src/rag_performance/api/schemas.py
# Purpose: Define Pydantic v2 data contracts for FastAPI request and response payloads.
# Description: Validates API inputs and structures output data for query execution,
# health status, telemetry reporting, citations, and knowledge base ingestion.

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    """Payload for submitting a RAG query."""

    question: str = Field(
        ...,
        min_length=1,
        description="The user question to answer using the knowledge base.",
    )
    request_id: str | None = Field(
        default=None,
        description="Optional tracking correlation identifier.",
    )

    @field_validator("question")
    @classmethod
    def validate_question_not_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only query strings."""
        if not value.strip():
            raise ValueError("question must not be empty or whitespace-only.")
        return value.strip()


class RetrievalSummary(BaseModel):
    """Summary of retrieval execution and matching metadata."""

    latency_ms: float
    k_configured: int
    documents_retrieved: int
    status: str


class TokenSummary(BaseModel):
    """Summary of LLM token consumption."""

    prompt_tokens: int | None = None
    generation_tokens: int | None = None
    total_tokens: int | None = None


class CacheSummary(BaseModel):
    """Summary of response cache status and lookup timing."""

    hit: bool
    lookup_latency_ms: float
    status: str


class QueryResponse(BaseModel):
    """Response payload returned by the query endpoint."""

    answer: str
    request_id: str
    total_latency_ms: float
    generation_latency_ms: float = 0.0
    ttft_ms: float | None = None
    sources: list[str] = Field(default_factory=list)
    cache: CacheSummary
    retrieval: RetrievalSummary
    tokens: TokenSummary


class HealthResponse(BaseModel):
    """Response payload for system health checks."""

    status: str
    chroma_connected: bool
    chroma_documents: int
    ollama_reachable: bool


class MetricsReportResponse(BaseModel):
    """Response payload for aggregated statistical performance reports."""

    requests: dict[str, Any]
    latencies_ms: dict[str, Any]
    tokens: dict[str, Any]
    context: dict[str, Any]


class IngestResponse(BaseModel):
    """Response payload for controlled knowledge base ingestion."""

    status: str
    documents_loaded: int
    chunks_created: int
    total_collection_records: int
