# pyright: reportMissingImports=false, reportUnknownParameterType=false
# Module: test_api
# Path: tests/unit/test_api.py
# Purpose: Automated unit tests for the FastAPI backend endpoints.
# Description: Validates API request/response contracts, validation errors,
# HTTP status codes, health checks, metrics, and ingestion using TestClient.

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from rag_performance.answer_generator import AnswerGenerator
from rag_performance.api.app import create_app
from rag_performance.api.dependencies import (
    get_answer_generator,
    get_embedding_provider,
    get_metrics_collector,
    get_metrics_repository,
    get_rag_pipeline,
    get_vector_store,
)
from rag_performance.embedding_provider import EmbeddingProvider
from rag_performance.metrics_collector import MetricsCollector
from rag_performance.metrics_store import (
    InMemoryMetricsStore,
    MetricsRepository,
)
from rag_performance.rag_pipeline import RAGPipeline
from rag_performance.telemetry import RequestTelemetry
from rag_performance.vector_store import VectorStore


@pytest.fixture
def mock_pipeline() -> MagicMock:
    """Provide a mocked RAGPipeline for API testing."""
    pipeline = MagicMock(spec=RAGPipeline)
    pipeline.last_telemetry = RequestTelemetry(
        request_id="api-test-req-001",
        total_latency_ms=25.0,
    )
    return pipeline


@pytest.fixture
def mock_collector() -> MagicMock:
    """Provide a mocked MetricsCollector for API testing."""
    collector = MagicMock(spec=MetricsCollector)
    collector.run_and_collect.return_value = "Mocked RAG Answer."
    return collector


@pytest.fixture
def mock_vector_store() -> MagicMock:
    """Provide a mocked VectorStore for health and ingestion testing."""
    store = MagicMock(spec=VectorStore)
    store.count_documents.return_value = 122
    return store


@pytest.fixture
def mock_generator() -> MagicMock:
    """Provide a mocked AnswerGenerator for isolated health checks."""
    generator = MagicMock(spec=AnswerGenerator)
    generator.ping.return_value = None
    return generator


@pytest.fixture
def mock_embedding_provider() -> MagicMock:
    """Provide a mocked EmbeddingProvider for isolated ingestion tests."""
    return MagicMock(spec=EmbeddingProvider)


@pytest.fixture
def mock_metrics_repository() -> MetricsRepository:
    """Provide an in-memory metrics repository for testing /metrics."""
    store = InMemoryMetricsStore()
    store.save(
        RequestTelemetry(
            request_id="test-metric-001",
            total_latency_ms=50.0,
        )
    )
    return store


@pytest.fixture
def client(
    mock_pipeline: MagicMock,
    mock_collector: MagicMock,
    mock_vector_store: MagicMock,
    mock_generator: MagicMock,
    mock_embedding_provider: MagicMock,
    mock_metrics_repository: MetricsRepository,
) -> TestClient:
    """Provide a FastAPI TestClient with overridden dependencies."""
    app = create_app()
    app.dependency_overrides[get_rag_pipeline] = lambda: mock_pipeline
    app.dependency_overrides[get_metrics_collector] = lambda: mock_collector
    app.dependency_overrides[get_vector_store] = lambda: mock_vector_store
    app.dependency_overrides[get_answer_generator] = lambda: mock_generator
    app.dependency_overrides[get_embedding_provider] = lambda: mock_embedding_provider
    app.dependency_overrides[get_metrics_repository] = lambda: mock_metrics_repository
    return TestClient(app)


def test_root_endpoint(client: TestClient) -> None:
    """Verify root probe returns online status."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_query_endpoint_success(
    client: TestClient,
    mock_collector: MagicMock,
) -> None:
    """Verify POST /query returns answer and telemetry."""
    response = client.post(
        "/api/v1/query",
        json={"question": "What is RAG?", "request_id": "api-test-req-001"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Mocked RAG Answer."
    assert data["request_id"] == "api-test-req-001"
    assert data["total_latency_ms"] == 25.0
    mock_collector.run_and_collect.assert_called_once()


def test_query_endpoint_rejects_blank_question(client: TestClient) -> None:
    """Verify POST /query returns 422 for blank questions."""
    response = client.post("/api/v1/query", json={"question": "   "})
    assert response.status_code == 422


def test_query_endpoint_handles_value_error(
    client: TestClient,
    mock_collector: MagicMock,
) -> None:
    """Verify domain ValueError is translated to HTTP 400."""
    mock_collector.run_and_collect.side_effect = ValueError("Invalid query constraint.")

    response = client.post(
        "/api/v1/query",
        json={"question": "Trigger error"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid query constraint."


def test_health_endpoint(client: TestClient) -> None:
    """Verify GET /health reports connectivity status."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["chroma_connected"] is True
    assert data["chroma_documents"] == 122
    assert data["ollama_reachable"] is True


def test_metrics_endpoint(client: TestClient) -> None:
    """Verify GET /metrics returns aggregated statistical report."""
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "requests" in data
    assert data["requests"]["total"] == 1


def test_ingest_endpoint(client: TestClient) -> None:
    """Verify POST /ingest triggers batch ingestion successfully."""
    response = client.post("/api/v1/ingest")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["total_collection_records"] == 122
