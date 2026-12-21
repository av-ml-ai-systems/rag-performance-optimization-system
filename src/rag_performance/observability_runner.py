# Module: observability_runner
# Path: src/rag_performance/observability_runner.py
# Purpose: Execute evaluation queries to collect an observability dataset.
# Description: Loads evaluation questions, executes the RAG pipeline via
# MetricsCollector against the persisted ChromaDB, and generates a report.

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_performance.answer_generator import AnswerGenerator
from rag_performance.caching import InMemoryResponseCache
from rag_performance.context_builder import ContextBuilder
from rag_performance.embeddings import OllamaEmbeddingProvider
from rag_performance.logging import get_logger
from rag_performance.metrics_collector import (
    MetricsCollector,
    ObservablePipeline,
)
from rag_performance.metrics_reporting import (
    MetricsAggregator,
    PerformanceReport,
)
from rag_performance.metrics_store import JsonlMetricsStore
from rag_performance.prompt_builder import PromptBuilder
from rag_performance.rag_pipeline import RAGPipeline
from rag_performance.retriever import Retriever
from rag_performance.vector_store import VectorStore

logger = get_logger(__name__)

DEFAULT_QUESTIONS_PATH = Path("data/evaluation/questions.jsonl")
DEFAULT_METRICS_PATH = Path("data/telemetry/optimized_retrieval_metrics.jsonl")
DEFAULT_REPORT_PATH = Path("data/telemetry/optimized_retrieval_report.json")


@dataclass(frozen=True)
class EvaluationCase:
    """Represent a single evaluation query from the benchmark dataset."""

    eval_id: str
    question: str
    answerable: bool


class ObservabilityBaselineRunner:
    """Coordinate execution of evaluation queries to collect telemetry."""

    def __init__(
        self,
        pipeline: ObservablePipeline,
        collector: MetricsCollector,
        aggregator: MetricsAggregator | None = None,
    ) -> None:
        """Initialize the runner with pipeline, collector, and aggregator."""
        self._pipeline = pipeline
        self._collector = collector
        self._aggregator = aggregator or MetricsAggregator()

    @staticmethod
    def load_evaluation_cases(
        questions_path: Path = DEFAULT_QUESTIONS_PATH,
    ) -> list[EvaluationCase]:
        """Load evaluation cases from a JSONL dataset file."""
        if not questions_path.exists():
            raise FileNotFoundError(
                f"Evaluation dataset not found: {questions_path}"
            )

        cases: list[EvaluationCase] = []
        with questions_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                item: Any = json.loads(stripped)
                if not isinstance(item, dict):
                    continue
                cases.append(
                    EvaluationCase(
                        eval_id=str(item["id"]),
                        question=str(item["question"]),
                        answerable=bool(item.get("answerable", True)),
                    )
                )
        return cases

    def run(
        self,
        cases: list[EvaluationCase],
        reset_store: bool = True,
        progress_callback: Callable[[str], None] | None = None,
        use_stream: bool = False,
    ) -> PerformanceReport:
        """Execute evaluation cases and return an aggregated report."""
        if reset_store:
            self._collector.clear()

        total = len(cases)
        for index, case in enumerate(cases, start=1):
            if progress_callback is not None:
                progress_callback(
                    f"[{index}/{total}] Running {case.eval_id}..."
                )
            try:
                if use_stream:
                    stream = self._collector.run_and_collect_stream(
                        pipeline=self._pipeline,
                        question=case.question,
                        request_id=case.eval_id,
                    )
                    list(stream)
                else:
                    self._collector.run_and_collect(
                        pipeline=self._pipeline,
                        question=case.question,
                        request_id=case.eval_id,
                    )
            except Exception as exc:
                logger.warning(
                    "Evaluation query failed (eval_id=%s, error=%s)",
                    case.eval_id,
                    type(exc).__name__,
                )

            telemetry = self._pipeline.last_telemetry
            if progress_callback is not None and telemetry is not None:
                status = "FAILED" if telemetry.error.occurred else "OK"
                progress_callback(
                    f"[{index}/{total}] {case.eval_id} {status} "
                    f"({telemetry.total_latency_ms:.1f} ms)"
                )

        records = self._collector.get_all()
        return self._aggregator.aggregate(records)


def run_optimized_cli() -> None:
    """Execute benchmark with full generation & retrieval optimizations."""
    embedding_provider = OllamaEmbeddingProvider(
        model="nomic-embed-text:latest"
    )
    vector_store = VectorStore(
        embedding_provider=embedding_provider,
        collection_name="rag_knowledge_base",
        persist_directory="data/chroma_db",
    )

    # Integrated with max_distance=0.60 (EXP-08) + Phase 6 optimizations
    pipeline = RAGPipeline(
        retriever=Retriever(vector_store=vector_store, k=4),
        context_builder=ContextBuilder(max_chars_per_chunk=550),
        prompt_builder=PromptBuilder(concise=True),
        answer_generator=AnswerGenerator(
            model="llama3.2:3b",
            temperature=0.0,
            stream=True,
        ),
        cache=InMemoryResponseCache(),
        max_distance=0.60,
    )

    store = JsonlMetricsStore(DEFAULT_METRICS_PATH)
    collector = MetricsCollector(store=store)
    runner = ObservabilityBaselineRunner(
        pipeline=pipeline,
        collector=collector,
    )

    cases = runner.load_evaluation_cases(DEFAULT_QUESTIONS_PATH)
    print("--- Phase 7: Fully Optimized Benchmark Execution ---")
    print(f"Connected to ChromaDB (records={vector_store.count_documents()})")
    print("Loaded 12 queries. Using Caching + Streaming + Concise + Trimming + Gating.")

    report = runner.run(
        cases=cases,
        reset_store=True,
        progress_callback=print,
        use_stream=True,
    )

    DEFAULT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_REPORT_PATH.write_text(
        json.dumps(report.to_dict(), indent=2),
        encoding="utf-8",
    )

    print("\n" + report.format_text())
    print(f"\nSaved fully optimized dataset to: {DEFAULT_METRICS_PATH}")
    print(f"Saved fully optimized report to: {DEFAULT_REPORT_PATH}")


if __name__ == "__main__":
    run_optimized_cli()