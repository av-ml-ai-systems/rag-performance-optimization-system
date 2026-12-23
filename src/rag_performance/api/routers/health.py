# Module: health_router
# Path: src/rag_performance/api/routers/health.py
# Purpose: Define HTTP GET /health endpoint for service monitoring.
# Description: Verifies ChromaDB persistence and Ollama connectivity
# returning a structured HealthResponse.

from __future__ import annotations

from fastapi import (  # pyright: ignore[reportMissingImports]
    APIRouter,
    Depends,
    HTTPException,
    status,
)

from rag_performance.answer_generator import AnswerGenerator
from rag_performance.api.dependencies import (
    get_answer_generator,
    get_vector_store,
)
from rag_performance.api.schemas import HealthResponse
from rag_performance.vector_store import VectorStore

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("", response_model=HealthResponse)  # pyright: ignore[reportUntypedFunctionDecorator]
def check_health(
    vector_store: VectorStore = Depends(get_vector_store),
    generator: AnswerGenerator = Depends(get_answer_generator),
) -> HealthResponse:
    """Check API readiness and backing dependency status."""
    chroma_connected = False
    doc_count = 0
    ollama_reachable = False

    try:
        doc_count = vector_store.count_documents()
        chroma_connected = True
    except Exception:
        chroma_connected = False

    try:
        generator.ping()
        ollama_reachable = True
    except Exception:
        ollama_reachable = False

    service_status = (
        "healthy" if (chroma_connected and ollama_reachable) else "degraded"
    )

    if not chroma_connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChromaDB vector store is unreachable.",
        )

    return HealthResponse(
        status=service_status,
        chroma_connected=chroma_connected,
        chroma_documents=doc_count,
        ollama_reachable=ollama_reachable,
    )
