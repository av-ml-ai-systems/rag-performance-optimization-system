# Module: ingest_router
# Path: src/rag_performance/api/routers/ingest.py
# Purpose: Define HTTP POST /ingest endpoint for knowledge base indexing.
# Description: Triggers controlled batch loading, chunking, and embedding
# of the project knowledge base into ChromaDB.

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends  # pyright: ignore[reportMissingImports]

from rag_performance.api.dependencies import (
    get_embedding_provider,
    get_vector_store,
)
from rag_performance.api.schemas import IngestResponse
from rag_performance.chunking import TextChunker
from rag_performance.embedding_provider import EmbeddingProvider
from rag_performance.ingestion import DocumentLoader
from rag_performance.vector_store import VectorStore

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


@router.post("", response_model=IngestResponse)  # pyright: ignore[reportUntypedFunctionDecorator]
def trigger_ingestion(
    vector_store: VectorStore = Depends(get_vector_store),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
) -> IngestResponse:
    """Execute controlled batch ingestion over data/knowledge_base/."""
    knowledge_base_path = Path("data/knowledge_base")

    loader = DocumentLoader()
    documents = loader.load_directory(knowledge_base_path)

    chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.split_documents(documents)

    vector_store.add_documents(chunks)
    total_records = vector_store.count_documents()

    return IngestResponse(
        status="success",
        documents_loaded=len(documents),
        chunks_created=len(chunks),
        total_collection_records=total_records,
    )
