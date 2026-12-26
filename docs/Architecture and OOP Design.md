# Architecture and OOP Design

## Purpose

Define and approve the software architecture and Object-Oriented Programming (OOP) design for Phase 2 of the RAG Performance Optimization System before implementation begins.

## Design Scope

The document will define:

1. **End-to-end architecture:** How documents move through ingestion, chunking, embedding generation, vector storage, retrieval, context construction, and answer generation with Ollama.
2. **Class responsibilities:** Which classes are needed and the responsibilities of each.
3. **Class relationships:** How components collaborate, including composition and interfaces where justified.
4. **Module boundaries:** How the code is organized into modules and packages.
5. **Dependency management:** How dependencies flow between components and how external systems are integrated.
6. **Testing strategy:** The unit, integration, and functional tests required to validate the design and implementation.

## Design Principles

- Introduce OOP from the beginning rather than adding it after implementation.
- Prefer cohesive classes with clear, well-defined responsibilities.
- Use composition and dependency injection when they provide a practical benefit.
- Avoid unnecessary abstractions, interfaces, and classes.
- Keep the architecture understandable, maintainable, and testable.
- Use LangChain where it provides meaningful functionality rather than introducing it unnecessarily.

# Architecture and OOP Design

## 1. End-to-End Architecture

The system follows a Retrieval-Augmented Generation (RAG) architecture that retrieves relevant information from documents and uses it to generate context-aware answers.

### Document Ingestion Pipeline

1. **Document ingestion:** Load source documents.
2. **Text chunking:** Split documents into smaller text segments while preserving relevant metadata.
3. **Embedding generation:** Convert each chunk into a numerical vector using an embedding model.
4. **Vector storage:** Store vectors, text chunks, and metadata in ChromaDB.

### Query Processing Pipeline

5. **Query input:** Receive a user's question.
6. **Query embedding:** Convert the question into a vector using the same embedding model used for document chunks.
7. **Retrieval:** Search ChromaDB for the most relevant document chunks.
8. **Context construction:** Assemble the retrieved chunks into a context for the language model.
9. **Prompt construction:** Combine the question, retrieved context, and instructions into a prompt.
10. **Answer generation:** Send the prompt to an Ollama-hosted language model.
11. **Response delivery:** Return the generated answer to the user.

Document ingestion and query processing are separate workflows. Documents are ingested into the vector store before questions are answered; the system does not need to reprocess all documents for every query.

## 2. OOP Design and Class Responsibilities

The system will use cohesive classes with clearly defined responsibilities.

- **DocumentLoader:** Loads source documents.
- **TextChunker:** Splits document text into chunks and preserves metadata.
- **EmbeddingProvider:** Generates embeddings for document chunks and user queries.
- **VectorStore:** Stores document chunks and embeddings and retrieves relevant results through ChromaDB.
- **Retriever:** Coordinates query embedding and relevant document retrieval.
- **ContextBuilder:** Builds context from retrieved chunks.
- **PromptBuilder:** Constructs the prompt supplied to the language model.
- **AnswerGenerator:** Interacts with Ollama to generate answers.
- **RAGPipeline:** Coordinates the query-processing workflow and connects the components.

These are proposed responsibilities, not a requirement to create a separate class for every operation. We will refine the class structure during design and avoid abstractions that do not provide a clear benefit.

## 3. Module Boundaries and Dependencies

Organize the implementation under `src/rag_performance/` by responsibility.

- **Ingestion:** Document loading and chunking.
- **Embeddings:** Embedding generation.
- **Storage and retrieval:** ChromaDB integration and relevant document retrieval.
- **Generation:** Context building, prompt construction, and Ollama integration.
- **Pipeline:** Coordination of the end-to-end workflow.

The final module structure will follow the approved class design. Avoid circular dependencies and keep external integrations isolated behind clear component boundaries.

## 4. External Components and Technology Stack

- **Python:** Core implementation language.
- **LangChain:** Used selectively for useful integrations and abstractions.
- **ChromaDB:** Vector storage and similarity search.
- **Ollama:** Local language model inference.
- **Embedding model:** Converts document chunks and queries into vectors.
- **pytest:** Unit, integration, and functional testing.
- **Ruff, MyPy, and Pyright:** Code quality, type checking, and static analysis.

The embedding model, language model, and relevant configuration will be selected and documented before implementation. The embedding model must remain consistent between document ingestion and query processing.

## 5. Testing Strategy

Testing will be introduced alongside implementation.

- **Unit tests:** Validate individual components in isolation.
- **Integration tests:** Validate interactions with ChromaDB, the embedding model, and Ollama.
- **Functional tests:** Validate document ingestion, retrieval, and answer generation.
- **End-to-end validation:** Confirm that a user question produces an answer grounded in retrieved document content.

External dependencies should be replaceable with test doubles where practical, without introducing unnecessary abstractions.

## 6. Design Principles

- Apply OOP from the beginning.
- Give each class a clear and cohesive responsibility.
- Prefer composition over unnecessary inheritance.
- Use dependency injection where it improves testability or flexibility.
- Keep external integrations separate from core workflow coordination.
- Use LangChain when it provides practical value.
- Avoid overengineering and premature optimization.
- Keep the implementation understandable, maintainable, and testable.

## 7. Generation Optimization Architecture & OOP Design (Phase 6)

### 7.1 Purpose & Motivation
Phase 5 empirically proved that LLM generation accounts for 99.74% of total RAG latency (~63.89 s mean). Generation optimization addresses this dominant bottleneck through three decoupled architectural mechanisms:
- Response Caching (EXP-01 / P0): Bypasses retrieval and LLM inference for repeated queries (<10 ms target).
- Streaming Delivery & TTFT (EXP-02 / P1): Transforms perceived responsiveness from ~64 s of blocking delay to <2.5 s Time to First Token.
- Prompt Conciseness (EXP-03 / P1): Reduces generated tokens to save wall-clock decoding time (~2.24 tokens/sec).

### 7.2 Architectural Boundaries & Decoupling
- Caching Independence: Core RAG components (Retriever, ContextBuilder, PromptBuilder, AnswerGenerator) have zero awareness of caching. Caching is coordinated exclusively at the pipeline boundary via dependency injection.
- Storage Decoupling: RAGPipeline depends only on the structural ResponseCache protocol. Concrete storage implementations (in-memory, disk, external) can be swapped without touching pipeline logic.
- Transport Decoupling: AnswerGenerator and RAGPipeline yield standard in-memory string iterators (Iterator[str]). Transport protocols (HTTP SSE, WebSockets, FastAPI StreamingResponse) are strictly deferred to Phase 8 (API Layer).

### 7.3 Protocols, Classes, & Component Responsibilities
- Module src/rag_performance/caching.py:
  - ResponseCache (Protocol): Structural contract defining get(query), set(query, answer), and clear().
  - CacheKeyNormalizer (Class): Encapsulates query normalization (lowercasing, whitespace trimming, punctuation stripping) and canonical SHA-256 key hashing.
  - InMemoryResponseCache (Class): Thread-safe dictionary-based implementation of ResponseCache.
- Module src/rag_performance/telemetry.py (Extensions):
  - CacheMetrics (Dataclass): Records cache hit status (hit, miss, bypassed) and lookup latency in milliseconds.
  - RequestTelemetry: Incorporates CacheMetrics and an experimental configuration dictionary into to_dict() serialization.
- Module src/rag_performance/answer_generator.py (Extensions):
  - stream_generate(prompt) -> Iterator[str]: Generator method yielding text fragments while capturing TTFT and token usage upon stream completion.
- Module src/rag_performance/rag_pipeline.py (Extensions):
  - Constructor Injection: Accepts optional cache (ResponseCache | None = None).
  - query(question, request_id): Checks cache prior to retrieval; on cache hit, returns answer instantly and logs hit telemetry; on miss, executes standard workflow and stores response.
  - query_stream(question, request_id) -> Iterator[str]: Coordinates retrieval, context assembly, and streaming generation, yielding tokens dynamically while maintaining context scope and telemetry recording.

### 7.4 Data Flows
- Cached Query Flow (Hit):
  User Query -> RAGPipeline -> Key Normalization -> ResponseCache.get() [HIT] -> Telemetry Recorded -> Return Cached Answer (<10 ms).
- Standard / Cache-Miss Flow:
  User Query -> RAGPipeline -> ResponseCache.get() [MISS] -> Retriever -> ContextBuilder -> PromptBuilder -> AnswerGenerator -> ResponseCache.set() -> Telemetry Recorded -> Return Answer.
- Streaming Query Flow:
  User Query -> RAGPipeline.query_stream() -> Retriever -> ContextBuilder -> PromptBuilder -> AnswerGenerator.stream_generate() -> Yield Token Chunks (TTFT < 2.5s) -> Finalize Telemetry on Stream Close.

## 8. Retrieval Optimization Architecture & OOP Design (Phase 7)

### 8.1 Purpose & Motivation
Phase 5 demonstrated that vector retrieval accounts for only 0.26% of total
runtime (~104 ms steady-state). Consequently, retrieval optimization in
Phase 7 is not primarily a latency-reduction effort. Instead, it is an
information-coverage, precision, and multi-source recall optimization aimed at
improving the relevance and compactness of context supplied to generation.

### 8.2 Architectural Boundaries & Controlled Re-indexing
- Collection Isolation: Experiments with alternative chunk sizes or embedding
  models must never overwrite the stable baseline collection
  (rag_knowledge_base). Dedicated experimental collections (e.g.,
  rag_exp_chunksize_500) will be used to ensure controlled comparisons.
- Query Parameterization: Query-time retrieval parameters (such as top-k)
  must be configurable per query through Retriever without coupling VectorStore
  to query-specific orchestration logic.
- Context Efficiency: Deduplication, chunk budgeting, and source formatting
  remain strictly encapsulated inside ContextBuilder, keeping RAGPipeline
  decoupled from chunk transformation details.

### 8.3 Component Responsibilities & Extensions
- Retriever (src/rag_performance/retriever.py):
  - Add optional runtime parameter k to retrieve(query, k=None).
  - Preserves instance-level default self._k when no override is provided.
  - Enforces input validation (k >= 1, query non-empty).
- VectorStore (src/rag_performance/vector_store.py):
  - Retains constructor injection for collection_name and persist_directory.
  - Supports isolated experimental index creation without code changes.
- TextChunker (src/rag_performance/chunking.py):
  - Retains constructor parameterization for chunk_size and chunk_overlap.
  - Used in isolated offline indexing scripts to evaluate alternative chunk
    densities without altering the default baseline parameters.
- ContextBuilder (src/rag_performance/context_builder.py):
  - Retains max_chars_per_chunk budgeting to evaluate the synergy between
    retrieval limits and context token footprints.

### 8.4 Integration Data Flows
- Isolated Re-indexing Flow:
  Raw Documents -> DocumentLoader -> TextChunker (Experimental Parameters) ->
  OllamaEmbeddingProvider -> VectorStore (Experimental Collection Name) ->
  Dedicated Disk Index.
- Dynamic Query Retrieval Flow:
  User Query -> RAGPipeline -> Retriever.retrieve(query, k=override) ->
  VectorStore.similarity_search(query, k) -> ContextBuilder.build(docs) ->
  PromptBuilder -> AnswerGenerator.

### 8.5 Quality & Sentinel Guardrails
- EVAL-010 Protection: Parameter tuning (e.g., reducing k) must not starve
  multi-source queries requiring both remote_work.pdf and it_security.md.
- EVAL-003 Protection: Chunk adjustments must not fragment travel policy rules
  such that mandatory manager approval details are omitted.
- EVAL-012 Protection: Retrieval changes must maintain proper negative
  constraint adherence on unanswerable questions without inducing hallucination.

## 9. FastAPI Backend Architecture & API Design (Phase 8)

### 9.1 Purpose & Role
The API layer exposes the RAG system through a clean, maintainable HTTP
interface for external clients, frontend dashboards, and automated systems.
It provides validated request/response contracts, predictable status codes,
health monitoring, performance reporting, and controlled knowledge ingestion
while keeping core RAG domain logic strictly decoupled from HTTP transport.

### 9.2 Package Structure & Module Boundaries
All API components reside in a dedicated subpackage:
src/rag_performance/api/
- __init__.py: Package exports.
- app.py: Application factory (create_app), CORS middleware, global error
  handlers, and router inclusion.
- schemas.py: Pydantic v2 request and response schemas isolating data contracts
  from domain entities.
- dependencies.py: Dependency injection providers utilizing functools.lru_cache
  and FastAPI Depends to supply singleton components safely.
- routers/: Cohesive resource-focused routers:
  - query.py: POST /query (question answering and execution telemetry).
  - health.py: GET /health (service, ChromaDB, and Ollama status).
  - metrics.py: GET /metrics (aggregated statistical telemetry reports).
  - ingest.py: POST /ingest (controlled knowledge base re-indexing).

### 9.3 Architectural Principles & Request Flow
- Thin Routers: Routers validate HTTP payloads, delegate execution to the
  injected MetricsCollector or RAGPipeline, and map results to response
  schemas. Routers contain zero vector search, prompt building, or LLM code.
- Request Execution Flow:
  Client -> Router -> MetricsCollector.run_and_collect() -> RAGPipeline ->
  Return Result + Telemetry -> Router maps to QueryResponse -> Client (200 OK).
- Telemetry Reuse: The API layer does not re-implement timing or logging. It
  consumes the existing RequestTelemetry produced by our observability layer.
- Error Translation: Domain exceptions are trapped and mapped to standard HTTP
  status codes (422 for validation, 503 for dependency failures, 500 for
  unhandled exceptions).

### 9.4 Dependency Injection & Singleton Management
- Lazy Singletons: Heavy infrastructure components (VectorStore, ChromaDB,
  InMemoryResponseCache, MetricsStore) are instantiated once and cached in
  dependencies.py.
- Built-in Optimizations: The default RAGPipeline supplied to routers is
  pre-configured with all verified Phase 6 and 7 optimizations:
  ResponseCache, ContextBuilder(max_chars_per_chunk=550),
  PromptBuilder(concise=True), and Retriever(max_distance=0.60).
- Test Isolation: API tests in tests/unit/ can substitute mocks instantly using
  FastAPI app.dependency_overrides without monkeypatching module globals or
  spawning local models.

### 9.5 API Surface Contracts
- POST /query: Accepts QueryRequest (question, optional request_id); returns
  QueryResponse (answer, request_id, total_latency_ms, cache_hit, retrieval,
  and token tallies).
- GET /health: Returns HealthResponse (status, chroma_connected,
  chroma_documents, ollama_reachable).
- GET /metrics: Returns MetricsReportResponse serializing aggregated telemetry
  from PerformanceReport.to_dict().
- POST /ingest: Triggers controlled batch ingestion over data/knowledge_base/
  without accepting arbitrary client filesystem paths; returns IngestResponse
  (documents_loaded, chunks_created, total_collection_records).

## 10. React Frontend Architecture & UI Design (Phase 9)

### 10.1 Purpose & Architectural Boundaries
- Presentation Layer Only: React handles UI rendering, user input, and HTTP
  requests. It performs zero retrieval, embeddings, or direct Ollama calls.
- Single Integration Point: FastAPI (/api/v1) is the sole communication
  boundary.
- Minimal State & Zero Bloat: Uses standard local React hooks (useState,
  useEffect, useCallback) without Redux, Zustand, or heavy UI frameworks.

### 10.2 Frontend Project Layout (frontend/)
- Technology: Vite + React + TypeScript + plain CSS (styles.css).
- Configuration: Environment-driven base URL via VITE_API_BASE_URL
  (defaulting to http://127.0.0.1:8000).
- Source Organization:
  - src/api/client.ts: Typed fetch() client and shared API contracts.
  - src/components/HealthStatus.tsx: Live ChromaDB & Ollama status badge.
  - src/components/QueryPanel.tsx: Question input, answer display, source
    citations, and per-request telemetry view.
  - src/components/PerformanceDashboard.tsx: Live API metrics and read-only
    Phase 5 vs. Phase 7 benchmark comparisons.
  - src/App.tsx: Top-level shell and view toggle (Ask RAG vs. Dashboard).

### 10.3 Aligned Backend Integration & Data Flow
- Query & Citations: POST /api/v1/query returns answer, request_id,
  total_latency_ms, generation_latency_ms, ttft_ms, sources (unique retrieved
  filenames), cache status, retrieval summary, and token counts.
- Isolated Live Metrics: Live API queries persist strictly to
  data/telemetry/api_metrics.jsonl, protecting frozen benchmark datasets.
- Benchmark Comparisons: GET /api/v1/metrics/experiments exposes read-only
  Phase 5 baseline and Phase 7 optimized JSON reports for dashboard rendering.

### 10.4 UI State & Null-Value Rules
- Loading States: Disable duplicate query submissions during local LLM runs
  and display clear loading indicators.
- Error Handling: Surface client-side blank validation and backend HTTP errors
  (422, 400, 500, 503, or offline network errors) clearly to the user.
- Null vs. Zero Distinction: Empty API metrics display an empty-state message;
  unavailable values (null/None such as P95 when n < 20, TTFT in blocking
  mode, or token counts in streaming mode) render explicitly as "N/A".