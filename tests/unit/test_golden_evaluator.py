# Module: test_golden_evaluator
# Path: tests/unit/test_golden_evaluator.py
# Purpose: Unit tests for the Phase 10 Golden Dataset evaluation runner.
# Description: Validates JSONL loading, source coverage calculations,
# failure resilience, and answer/report persistence in isolation.

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from rag_performance.golden_evaluator import (
    GoldenCase,
    GoldenEvaluationRunner,
)
from rag_performance.metrics_collector import MetricsCollector
from rag_performance.metrics_store import InMemoryMetricsStore
from rag_performance.telemetry import (
    ErrorMetrics,
    LLMMetrics,
    RequestTelemetry,
    RetrievalMetrics,
)


class FakeGoldenPipeline:
    """Lightweight pipeline double simulating answers and source citations."""

    def __init__(self) -> None:
        self._last_telemetry: RequestTelemetry | None = None

    @property
    def last_telemetry(self) -> RequestTelemetry | None:
        """Return latest recorded telemetry."""
        return self._last_telemetry

    def query(self, question: str, request_id: str | None = None) -> str:
        """Simulate query execution with source citations or failure."""
        req_id = request_id or "auto"
        if req_id == "FAIL-01":
            self._last_telemetry = RequestTelemetry(
                request_id=req_id,
                total_latency_ms=10.0,
                error=ErrorMetrics(
                    occurred=True,
                    stage="llm",
                    message="RuntimeError: Simulated error",
                ),
            )
            raise RuntimeError("Simulated error")

        self._last_telemetry = RequestTelemetry(
            request_id=req_id,
            total_latency_ms=100.0,
            retrieval=RetrievalMetrics(
                latency_ms=10.0,
                k_configured=4,
                documents_retrieved=2,
                status="success",
                sources=["business_travel.md"],
            ),
            llm=LLMMetrics(
                model="llama3.2:3b",
                latency_ms=90.0,
                prompt_tokens=200,
                generation_tokens=50,
                total_tokens=250,
                status="success",
            ),
        )
        return f"Grounded answer for: {question}"

    def query_stream(
        self, question: str, request_id: str | None = None
    ) -> Iterator[str]:
        """Simulate streaming execution."""
        yield self.query(question, request_id=request_id)


def test_load_golden_cases_parses_jsonl(tmp_path: Path) -> None:
    """Load GoldenCase objects from a JSONL file."""
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        '{"id":"EVAL-001","category":"single_doc","question":"Q1?",'
        '"expected_sources":["a.md"],"expected_facts":["F1"],'
        '"expected_behavior":"B1","answerable":true}\n',
        encoding="utf-8",
    )

    cases = GoldenEvaluationRunner.load_golden_cases(dataset)

    assert len(cases) == 1
    assert cases[0].eval_id == "EVAL-001"
    assert cases[0].category == "single_doc"
    assert cases[0].expected_sources == ["a.md"]
    assert cases[0].expected_facts == ["F1"]
    assert cases[0].answerable is True


def test_compute_source_coverage() -> None:
    """Verify full-hit flag and fractional expected-source coverage."""
    assert GoldenEvaluationRunner.compute_source_coverage([], ["a.md"]) == (
        True,
        1.0,
    )
    assert GoldenEvaluationRunner.compute_source_coverage(
        ["a.md", "b.md"], ["a.md", "b.md", "c.md"]
    ) == (True, 1.0)
    assert GoldenEvaluationRunner.compute_source_coverage(
        ["a.md", "b.md"], ["a.md", "c.md"]
    ) == (False, 0.5)
    assert GoldenEvaluationRunner.compute_source_coverage(["a.md"], ["b.md"]) == (
        False,
        0.0,
    )


def test_evaluate_persists_answers_telemetry_and_report(
    tmp_path: Path,
) -> None:
    """Verify full Golden evaluation saves answers, metrics, and report."""
    collector = MetricsCollector(store=InMemoryMetricsStore())
    pipeline = FakeGoldenPipeline()
    runner = GoldenEvaluationRunner(pipeline=pipeline, collector=collector)

    cases = [
        GoldenCase(
            eval_id="EVAL-003",
            category="single_doc",
            question="Travel rules?",
            expected_sources=["business_travel.md"],
            expected_facts=["Manager approval required."],
            expected_behavior="Include manager approval.",
            answerable=True,
        ),
        GoldenCase(
            eval_id="FAIL-01",
            category="single_doc",
            question="Failing query?",
            expected_sources=["a.md"],
            expected_facts=[],
            expected_behavior="Fail safely.",
            answerable=True,
        ),
    ]

    answers_path = tmp_path / "answers.jsonl"
    report_path = tmp_path / "report.json"

    report = runner.evaluate(
        cases=cases,
        answers_path=answers_path,
        report_path=report_path,
    )

    assert report.total_requests == 2
    assert report.successful_requests == 1
    assert report.failed_requests == 1
    assert report.total_tokens.mean == pytest.approx(250.0)

    assert report_path.exists()
    saved_lines = [
        json.loads(line)
        for line in answers_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(saved_lines) == 2
    assert saved_lines[0]["id"] == "EVAL-003"
    assert saved_lines[0]["full_source_hit"] is True
    assert saved_lines[0]["retrieved_sources"] == ["business_travel.md"]
    assert saved_lines[1]["error"] == "RuntimeError: Simulated error"
