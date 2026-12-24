# Module: query_router
# Path: src/rag_performance/api/routers/query.py
# Purpose: Define HTTP POST /query endpoint for RAG question answering.
# Description: Coordinates pipeline query execution, metric collection,
# and response mapping with source citations into validated Pydantic schemas.

from __future__ import annotations

from fastapi import APIRouter, Depends  # pyright: ignore[reportMissingImports]

from rag_performance.api.dependencies import (
    get_metrics_collector,
    get_rag_pipeline,
)
from rag_performance.api.schemas import (
    CacheSummary,
    QueryRequest,
    QueryResponse,
    RetrievalSummary,
    TokenSummary,
)
from rag_performance.metrics_collector import (
    MetricsCollector,
    ObservablePipeline,
)

router = APIRouter(prefix="/query", tags=["Query"])


@router.post("", response_model=QueryResponse)  # pyright: ignore[reportUntypedFunctionDecorator]
def execute_query(
    payload: QueryRequest,
    pipeline: ObservablePipeline = Depends(get_rag_pipeline),
    collector: MetricsCollector = Depends(get_metrics_collector),
) -> QueryResponse:
    """Execute a RAG query and return the answer with execution telemetry."""
    answer = collector.run_and_collect(
        pipeline=pipeline,
        question=payload.question,
        request_id=payload.request_id,
    )

    telemetry = pipeline.last_telemetry
    if telemetry is None:
        from rag_performance.telemetry import RequestTelemetry

        telemetry = RequestTelemetry(
            request_id=payload.request_id or "unknown",
            total_latency_ms=0.0,
        )

    return QueryResponse(
        answer=answer,
        request_id=telemetry.request_id,
        total_latency_ms=telemetry.total_latency_ms,
        generation_latency_ms=telemetry.llm.latency_ms,
        ttft_ms=telemetry.llm.ttft_ms,
        sources=telemetry.retrieval.sources,
        cache=CacheSummary(
            hit=telemetry.cache.hit,
            lookup_latency_ms=telemetry.cache.lookup_latency_ms,
            status=telemetry.cache.status,
        ),
        retrieval=RetrievalSummary(
            latency_ms=telemetry.retrieval.latency_ms,
            k_configured=telemetry.retrieval.k_configured,
            documents_retrieved=telemetry.retrieval.documents_retrieved,
            status=telemetry.retrieval.status,
        ),
        tokens=TokenSummary(
            prompt_tokens=telemetry.llm.prompt_tokens,
            generation_tokens=telemetry.llm.generation_tokens,
            total_tokens=telemetry.llm.total_tokens,
        ),
    )
