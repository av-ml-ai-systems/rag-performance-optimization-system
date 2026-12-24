# Module: metrics_router
# Path: src/rag_performance/api/routers/metrics.py
# Purpose: Define HTTP GET /metrics endpoints for telemetry reporting.
# Description: Loads historical RAG telemetry records, computes performance
# summaries, and serves frozen benchmark reports for dashboard comparisons.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends  # pyright: ignore[reportMissingImports]

from rag_performance.api.dependencies import get_metrics_repository
from rag_performance.api.schemas import MetricsReportResponse
from rag_performance.metrics_reporting import MetricsAggregator
from rag_performance.metrics_store import MetricsRepository

router = APIRouter(prefix="/metrics", tags=["Metrics"])

BASELINE_REPORT_PATH = Path("data/telemetry/baseline_report.json")
OPTIMIZED_REPORT_PATH = Path("data/telemetry/optimized_retrieval_report.json")


@router.get("", response_model=MetricsReportResponse)  # pyright: ignore[reportUntypedFunctionDecorator]
def get_metrics_summary(
    repository: MetricsRepository = Depends(get_metrics_repository),
) -> MetricsReportResponse:
    """Retrieve historical telemetry records and return statistical report."""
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


@router.get("/experiments")  # pyright: ignore[reportUntypedFunctionDecorator]
def get_experiment_benchmarks() -> dict[str, Any]:
    """Return frozen Phase 5 baseline and Phase 7 optimized reports."""
    baseline: dict[str, Any] = {}
    optimized: dict[str, Any] = {}

    if BASELINE_REPORT_PATH.exists():
        baseline = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))

    if OPTIMIZED_REPORT_PATH.exists():
        optimized = json.loads(OPTIMIZED_REPORT_PATH.read_text(encoding="utf-8"))

    return {
        "baseline": baseline,
        "optimized": optimized,
    }
