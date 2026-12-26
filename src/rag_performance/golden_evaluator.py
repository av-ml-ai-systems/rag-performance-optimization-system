# Module: golden_evaluator
# Path: src/rag_performance/golden_evaluator.py
# Purpose: Execute controlled Golden Dataset evaluations for Phase 10.
# Description: Runs baseline and optimized pipeline configurations against
# golden_questions.jsonl, saving telemetry, answers, and retrieval scores.

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_performance.answer_generator import AnswerGenerator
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

DEFAULT_GOLDEN_PATH = Path("data/evaluation/golden_questions.jsonl")
DEFAULT_TELEMETRY_DIR = Path("data/telemetry")


@dataclass(frozen=True)
class GoldenCase:
    """Represent a single Golden Dataset validation case."""

    eval_id: str
    category: str
    question: str
    expected_sources: list[str]
    expected_facts: list[str]
    expected_behavior: str
    answerable: bool


class GoldenEvaluationRunner:
    """Run controlled baseline vs. optimized evaluations over Golden Dataset."""

    def __init__(
        self,
        pipeline: ObservablePipeline,
        collector: MetricsCollector,
        aggregator: MetricsAggregator | None = None,
    ) -> None:
        """Initialize the runner with injected pipeline and collector."""
        self._pipeline = pipeline
        self._collector = collector
        self._aggregator = aggregator or MetricsAggregator()

    @staticmethod
    def load_golden_cases(
        questions_path: Path = DEFAULT_GOLDEN_PATH,
    ) -> list[GoldenCase]:
        """Load Golden Dataset cases from JSONL."""
        if not questions_path.exists():
            raise FileNotFoundError(f"Golden dataset not found: {questions_path}")

        cases: list[GoldenCase] = []
        with questions_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                item: Any = json.loads(stripped)
                if not isinstance(item, dict):
                    continue
                cases.append(
                    GoldenCase(
                        eval_id=str(item["id"]),
                        category=str(item.get("category", "general")),
                        question=str(item["question"]),
                        expected_sources=[
                            str(s) for s in item.get("expected_sources", [])
                        ],
                        expected_facts=[str(f) for f in item.get("expected_facts", [])],
                        expected_behavior=str(item.get("expected_behavior", "")),
                        answerable=bool(item.get("answerable", True)),
                    )
                )
        return cases

    @staticmethod
    def compute_source_coverage(
        expected_sources: list[str],
        retrieved_sources: list[str],
    ) -> tuple[bool, float]:
        """Compute full-hit flag and fractional expected-source coverage."""
        if not expected_sources:
            return True, 1.0
        expected_set = set(expected_sources)
        retrieved_set = set(retrieved_sources)
        matched = expected_set.intersection(retrieved_set)
        coverage = len(matched) / len(expected_set)
        return len(matched) == len(expected_set), coverage

    def evaluate(
        self,
        cases: list[GoldenCase],
        answers_path: Path,
        report_path: Path,
        progress_callback: Callable[[str], None] | None = None,
    ) -> PerformanceReport:
        """Execute all cases, persist telemetry and answers, return report."""
        self._collector.clear()
        answers_path.parent.mkdir(parents=True, exist_ok=True)
        if answers_path.exists():
            answers_path.unlink()

        total = len(cases)
        for index, case in enumerate(cases, start=1):
            if progress_callback is not None:
                progress_callback(
                    f"[{index}/{total}] Running {case.eval_id} ({case.category})..."
                )

            answer_text = ""
            error_msg: str | None = None
            try:
                answer_text = self._collector.run_and_collect(
                    pipeline=self._pipeline,
                    question=case.question,
                    request_id=case.eval_id,
                )
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Golden evaluation query failed (id=%s, err=%s)",
                    case.eval_id,
                    type(exc).__name__,
                )

            telemetry = self._pipeline.last_telemetry
            retrieved_sources = (
                telemetry.retrieval.sources if telemetry is not None else []
            )
            full_hit, coverage = self.compute_source_coverage(
                case.expected_sources, retrieved_sources
            )
            latency_ms = telemetry.total_latency_ms if telemetry is not None else 0.0

            answer_record = {
                "id": case.eval_id,
                "category": case.category,
                "answerable": case.answerable,
                "question": case.question,
                "expected_sources": case.expected_sources,
                "retrieved_sources": retrieved_sources,
                "full_source_hit": full_hit,
                "source_coverage": coverage,
                "expected_facts": case.expected_facts,
                "expected_behavior": case.expected_behavior,
                "answer": answer_text,
                "error": error_msg,
                "latency_ms": latency_ms,
            }
            with answers_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(answer_record, ensure_ascii=False) + "\n")

            if progress_callback is not None:
                status = "FAILED" if error_msg else "OK"
                progress_callback(
                    f"[{index}/{total}] {case.eval_id} {status} "
                    f"({latency_ms:.1f} ms, hit={full_hit})"
                )

        records = self._collector.get_all()
        report = self._aggregator.aggregate(records)

        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report.to_dict(), indent=2),
            encoding="utf-8",
        )
        return report


def build_pipeline_for_mode(mode: str) -> RAGPipeline:
    """Build baseline or optimized RAGPipeline over persisted ChromaDB."""
    embedding_provider = OllamaEmbeddingProvider(model="nomic-embed-text:latest")
    vector_store = VectorStore(
        embedding_provider=embedding_provider,
        collection_name="rag_knowledge_base",
        persist_directory="data/chroma_db",
    )
    doc_count = vector_store.count_documents()
    if doc_count == 0:
        raise RuntimeError(
            "ChromaDB collection 'rag_knowledge_base' in data/chroma_db "
            "is empty. Ingest documents before running Golden evaluation."
        )
    print(f"Connected to ChromaDB (records={doc_count}) | mode={mode}")

    if mode == "baseline":
        return RAGPipeline(
            retriever=Retriever(vector_store=vector_store, k=4),
            context_builder=ContextBuilder(max_chars_per_chunk=None),
            prompt_builder=PromptBuilder(concise=False),
            answer_generator=AnswerGenerator(
                model="llama3.2:3b",
                temperature=0.0,
                stream=False,
            ),
            cache=None,
            max_distance=None,
        )

    if mode == "optimized":
        return RAGPipeline(
            retriever=Retriever(vector_store=vector_store, k=4),
            context_builder=ContextBuilder(max_chars_per_chunk=550),
            prompt_builder=PromptBuilder(concise=True),
            answer_generator=AnswerGenerator(
                model="llama3.2:3b",
                temperature=0.0,
                stream=False,
            ),
            cache=None,
            max_distance=0.60,
        )

    raise ValueError(f"Unsupported evaluation mode: {mode}")


def main() -> None:
    """CLI entrypoint for Phase 10 Golden Dataset evaluation."""
    parser = argparse.ArgumentParser(
        description="Run Golden Dataset evaluation in baseline or optimized mode."
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "optimized"],
        required=True,
        help="Pipeline configuration mode to evaluate.",
    )
    args = parser.parse_args()

    mode: str = args.mode
    metrics_path = DEFAULT_TELEMETRY_DIR / f"golden_{mode}_metrics.jsonl"
    answers_path = DEFAULT_TELEMETRY_DIR / f"golden_{mode}_answers.jsonl"
    report_path = DEFAULT_TELEMETRY_DIR / f"golden_{mode}_report.json"

    pipeline = build_pipeline_for_mode(mode)
    collector = MetricsCollector(store=JsonlMetricsStore(metrics_path))
    runner = GoldenEvaluationRunner(pipeline=pipeline, collector=collector)

    cases = runner.load_golden_cases(DEFAULT_GOLDEN_PATH)
    print(f"Loaded {len(cases)} Golden cases. Starting {mode} pass...")

    report = runner.evaluate(
        cases=cases,
        answers_path=answers_path,
        report_path=report_path,
        progress_callback=print,
    )

    print("\n" + report.format_text())
    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved answers to: {answers_path}")
    print(f"Saved report to:  {report_path}")


if __name__ == "__main__":
    main()
