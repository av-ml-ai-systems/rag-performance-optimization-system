# Module: metrics_router
# Path: src/rag_performance/api/routers/metrics.py
# Purpose: Define HTTP GET /metrics endpoint for telemetry reporting.
# Description: Loads historical RAG telemetry records and computes
# statistical performance summaries using MetricsAggregator.

from __future__ import annotations

from fastapi import APIRouter, Depends  # pyright: ignore[reportMissingImports]

from rag_performance.api.dependencies import get_metrics_repository
from rag_performance.api.schemas import MetricsReportResponse
from rag_performance.metrics_reporting import MetricsAggregator
from rag_performance.metrics_store import MetricsRepository

router = APIRouter(prefix="/metrics", tags=["Metrics"])


@router.get("", response_model=MetricsReportResponse)  # pyright: ignore[reportUntypedFunctionDecorator]
def get_metrics_summary(
    repository: MetricsRepository = Depends(get_metrics_repository),
) -> MetricsReportResponse:
    """Retrieve historical telemetry records and
    return statistical performance report."""
    records = repository.load_all()
    aggregator = MetricsAggregator()
    report = aggregator.aggregate(records)

    report_dict = report.to_dict()
    return MetricsReportResponse(
        requests=report_dict["requests"],
        latencies_ms=report_dict["latencies_ms"],
        tokens=report_dict["tokens"],
        context=report_dict["context"],
    )
