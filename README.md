# RAG Performance Optimization System

<!-- Technology Icons / Badges Space: Python | LangChain | ChromaDB | Ollama | FastAPI | React | TypeScript | Vite | pytest | Ruff | MyPy | Pyright | uv -->

A modular, object-oriented Retrieval-Augmented Generation (RAG) system built to systematically **measure, diagnose, and optimize** latency, token consumption, and retrieval quality on local hardware—without sacrificing factual grounding.

**Core Engineering Loop:**  
`Build Baseline -> Instrument -> Measure -> Identify Bottlenecks -> Design Experiments -> Optimize -> Validate -> Document Trade-offs`

---

## 1. Project Overview & Problem Statement

Most local RAG tutorials stop once a chatbot returns an answer. In practice, running a local 3B LLM over retrieved policy documents on CPU/RAM introduces severe operational bottlenecks (over **60 seconds per query** in our baseline) and hidden quality pitfalls (verbose omissions, multi-source crowding, and unanswerable hallucinations).

This project treats RAG performance engineering as a disciplined, evidence-based loop:
- Establish a clean OOP baseline before optimizing anything.
- Build a decoupled observability layer to isolate exact stage costs and token usage.
- Formulate testable hypotheses targeting proven bottlenecks rather than guessing.
- Validate every optimization against a 22-question Golden Dataset and quality sentinels, rejecting changes that hurt retrieval recall.

---

## 2. Key Capabilities

- **Modular OOP RAG Pipeline (`src/rag_performance/`):** Decoupled ingestion (`DocumentLoader`, `TextChunker`, `OllamaEmbeddingProvider`, `VectorStore`) and query execution (`Retriever`, `ContextBuilder`, `PromptBuilder`, `AnswerGenerator`, `RAGPipeline`).
- **Decoupled Observability:** Thread-safe `request_id` propagation (`contextvars`), structured privacy-safe logging (zero raw prompts or chunk text in logs), monotonic sub-millisecond timing (`ExecutionTimer`), live Ollama token extraction, streaming TTFT tracking, JSONL persistence, and statistical aggregation (`mean`, `median`, `min`, `max`, `stdev`, `P90`, `P95`).
- **Evidence-Based Optimizations:** Normalized SHA-256 `InMemoryResponseCache` with TTL/FIFO eviction, streaming token delivery (`query_stream`), concise prompt strategies, chunk character budgeting (`550` chars/chunk), and optional runtime `k` / `max_distance` overrides.
- **FastAPI Backend (`src/rag_performance/api/`):** Thin REST routers (`/api/v1/query`, `/api/v1/health`, `/api/v1/metrics`, `/api/v1/metrics/experiments`, `/api/v1/ingest`) with Pydantic v2 validation, dependency injection, and global HTTP error translation.
- **Lightweight React UI & Dashboard (`frontend/`):** Minimal Vite + React + TypeScript interface for live question answering, source citations, per-request telemetry, and Phase 5 vs. Phase 7 benchmark comparisons.

---

## 3. React Interface Screenshots

*(Visual evidence assets will be captured locally from the live React + FastAPI application and embedded here under `docs/images/` in Milestone 2:)*
- **Screenshot 1 — RAG Interaction:** Question submission, loading/error handling, and grounded answer generation.
- **Screenshot 2 — Retrieval Inspection & Telemetry:** Cited policy filenames, chunk counts, cache hit/miss badges, latencies, and token counts.
- **Screenshot 3 — Performance Dashboard:** Live API metrics and Phase 5 Baseline vs. Phase 7 Optimized comparisons.

---

## 4. System Architecture

The system enforces strict separation of concerns across five layers: presentation (`frontend/`), HTTP boundary (`api/`), RAG orchestration (`RAGPipeline`), domain/infrastructure components, and decoupled observability (`logging`, `telemetry`, `metrics_*`):

```
+-----------------------------------------------------------------------+
|                         OFFLINE INGESTION FLOW                        |
|  data/knowledge_base/ (8 files: .md, .txt, .pdf)                      |
|     -> DocumentLoader -> TextChunker (1000 chars, 200 overlap)        |
|     -> OllamaEmbeddingProvider (nomic-embed-text:latest)              |
|     -> VectorStore -> ChromaDB (data/chroma_db/, 122 chunks)          |
+-----------------------------------------------------------------------+

+-----------------------------------------------------------------------+
|                          RUNTIME QUERY FLOW                           |
|  React UI (frontend/)                                                 |
|     |  HTTP REST (VITE_API_BASE_URL)                                  |
|     v                                                                 |
|  FastAPI Backend (src/rag_performance/api/)                           |
|     ├── GET  /api/v1/health               -> VectorStore + Ollama     |
|     ├── GET  /api/v1/metrics              -> MetricsAggregator        |
|     ├── GET  /api/v1/metrics/experiments  -> Phase 5 & 7 JSON Reports |
|     ├── POST /api/v1/ingest               -> Controlled Batch Ingest  |
|     └── POST /api/v1/query                                            |
|            |                                                          |
|            v                                                          |
|     MetricsCollector (run_and_collect -> data/telemetry/api_metrics)  |
|            |                                                          |
|            v                                                          |
|     RAGPipeline (RequestContext scope + ExecutionTimer)               |
|            ├── ResponseCache.get() [HIT -> < 10 ms, 0 tokens]         |
|            └── [MISS] -> Retriever (k=4)                              |
|                       -> ContextBuilder (550 chars/chunk)             |
|                       -> PromptBuilder (concise=True)                 |
|                       -> AnswerGenerator (llama3.2:3b)                |
|                       -> ResponseCache.set() + Return QueryResponse   |
+-----------------------------------------------------------------------+
```

---

## 5. Repository Structure

```
rag-performance-optimization-system/
├── data/
│   ├── chroma_db/                  # Persistent ChromaDB index (gitignored)
│   ├── evaluation/
│   │   ├── questions.jsonl         # Original 12-question baseline benchmark
│   │   └── golden_questions.jsonl  # Phase 10 22-question Golden Dataset
│   ├── knowledge_base/             # 8 policy source files (.md, .txt, .pdf)
│   └── telemetry/                  # Baseline, optimized, & live API telemetry
├── docs/                           # Architecture, observability, & phase reports
│   └── images/                     # React UI visual assets
├── frontend/                       # Vite + React + TypeScript UI & dashboard
│   ├── src/
│   │   ├── api/client.ts           # Typed FastAPI fetch client
│   │   ├── components/             # HealthStatus, QueryPanel, PerformanceDashboard
│   │   ├── App.tsx
│   │   └── index.css
│   ├── .env.example
│   └── package.json
├── src/rag_performance/            # Modular OOP Python backend & RAG core
│   ├── api/                        # FastAPI app, schemas, dependencies, routers
│   ├── answer_generator.py
│   ├── caching.py
│   ├── chunking.py
│   ├── context_builder.py
│   ├── embedding_provider.py
│   ├── embeddings.py
│   ├── golden_evaluator.py
│   ├── ingestion.py
│   ├── logging.py
│   ├── metrics_collector.py
│   ├── metrics_reporting.py
│   ├── metrics_store.py
│   ├── observability_runner.py
│   ├── prompt_builder.py
│   ├── rag_pipeline.py
│   ├── retriever.py
│   ├── telemetry.py
│   └── vector_store.py
├── tests/
│   ├── integration/                # Live ChromaDB & Ollama integration tests
│   └── unit/                       # 142 isolated unit & API TestClient tests
├── .gitignore
├── .pre-commit-config.yaml
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```

---

## 6. Technology Stack

- **Core & AI:** Python 3.12 (`uv`), LangChain (`langchain-chroma`, `langchain-ollama`, `langchain-text-splitters`), ChromaDB, Ollama (`llama3.2:3b` for generation, `nomic-embed-text:latest` for embeddings), `pypdf`
- **Backend API:** FastAPI, Pydantic v2, Uvicorn, HTTPX
- **Frontend UI:** React, TypeScript, Vite, plain CSS, Oxlint
- **Testing & Quality Gates:** `pytest` (142 unit tests + live integration tests), Ruff, MyPy (`--strict`), Pyright, `pre-commit`

---

## 7. Performance Optimization Methodology & Decisions

Phase 5 baseline telemetry proved that **LLM generation accounted for 99.74%** of total query latency (`63.89 s` out of `64.06 s` mean), while ChromaDB retrieval (`0.26%`) and Python context/prompt formatting (`<0.001%`) were non-bottlenecks. Every subsequent experiment followed `Baseline -> Hypothesis -> Controlled Change -> Measure -> Quality Validation -> Keep or Reject`:

- **Response Caching (`EXP-01`) — ACCEPTED:** Injected `InMemoryResponseCache` via the `ResponseCache` protocol. Eliminates retrieval and LLM execution on repeated normalized queries (`0.043 ms` live API cache hit, `0` tokens).
- **Streaming Delivery & TTFT (`EXP-02`) — ACCEPTED:** Added `stream_generate()` and `query_stream()`. Reduced perceived wait time from ~64 s blocking silence to `578.39–603.65 ms` TTFT on isolated runs.
- **Prompt Conciseness (`EXP-03`) — ACCEPTED:** Added `PromptBuilder(concise=True)` removing conversational filler. Cut median output tokens in half and resolved historical omission of manager approval on sentinel `EVAL-003`.
- **Context Chunk Budgeting (`EXP-04`) — ACCEPTED:** Added `ContextBuilder(max_chars_per_chunk=550)` to cut prefill tokens while keeping all `k=4` retrieved sources intact for multi-source synthesis (`EVAL-010`).
- **Retrieval Top-k Tuning (`EXP-06`) — NEUTRAL (Kept `k=4`):** Empirical sweep (`k=2..5`) proved `k < 4` starves multi-source `EVAL-010` (`it_security.md` only surfaces at `k=5`). Kept `k=4` default with optional runtime `k` override on `Retriever`.
- **Distance-Threshold Gating (`EXP-08`) — REJECTED AS DEFAULT (Optional Only):** A rigid `max_distance=0.60` accelerated unanswerable `EVAL-012` (`48.6 s -> 4.7 s`) but caused a false-negative regression on valid paraphrased `GOLD-019` (`dist=0.6605` vs `EVAL-012` `dist=0.6324`). Because dense distance distributions overlap, `max_distance` defaults to `None` in production (`dependencies.py`) to protect recall, while remaining an optional override.
- **Model Replacement / Routing — REJECTED / DEFERRED:** `llama3.2:3b` provides the optimal balance on 16 GB RAM without multi-model operational complexity.

---

## 8. Experimental Results & Golden Dataset Validation (`n=22`)

Evaluated under identical cold-cache blocking conditions across 22 controlled Golden Dataset queries (`data/evaluation/golden_questions.jsonl`: 19 answerable across 6 categories + 3 out-of-corpus):

- **Total Latency (Cold Pass):** Mean `61.77 s -> 33.47 s` (**-45.8%**); Median `61.00 s -> 31.87 s` (**-47.8%**); P95 `82.29 s -> 62.32 s` (**-24.3%**). Zero per-query latency regressions.
- **Generation Latency:** Mean `61.49 s -> 33.34 s` (**-45.8%**).
- **Prompt Tokens (Prefill):** Mean `971.0 -> 559.0` (**-42.4%**).
- **Generation Tokens (Output):** Mean `156.73 -> 91.91` (**-41.4%**; median `148.0 -> 72.0`).
- **Total Tokens:** Mean `1,127.73 -> 650.91` (**-42.3%**).
- **Context Footprint:** Mean `4,336.73 -> 2,298.27` chars (**-47.0%**).
- **Warm Cache Hit (Supplemental):** `0.043 ms` (`>99.98%` latency drop, `0` tokens).
- **Quality & Sentinels:** `22/22` queries completed; `EVAL-003` manager approval completeness resolved; `3/3` out-of-corpus refusals (`EVAL-012`, `GOLD-021`, `GOLD-022`) with zero hallucination; `GOLD-019` paraphrased recall restored to `100%` grounded (`it_security.md`, `remote_work.pdf`) after restoring `max_distance=None`.

---

## 9. Testing & Quality Gates

- **Unit Tests:** `uv run pytest tests/unit/ -v` (**142 passed**, isolated from Ollama and ChromaDB via test doubles and FastAPI `dependency_overrides`).
- **Static Quality Gates:** Ruff (`ruff check`, `ruff format`), strict MyPy (`mypy --strict src/`), Pyright (`pyright`), and frontend checks (`tsc -b && vite build`, `oxlint`).
- **Integration & Golden Evaluation:** Dedicated integration tests in `tests/integration/` and controlled benchmark runners (`golden_evaluator.py`, `observability_runner.py`).

---

## 10. Installation & Execution

### Prerequisites
- Python 3.12+ and `uv`
- Node.js 20+ and `npm`
- Ollama installed and running locally

### 1. Clone, Install, and Pull Models
```
git clone https://github.com/av-ml-ai-systems/rag-performance-optimization-system.git
cd rag-performance-optimization-system

uv sync
npm --prefix frontend install

ollama pull llama3.2:3b
ollama pull nomic-embed-text:latest
```

*(Optional: copy `frontend/.env.example` to `frontend/.env` if your FastAPI server runs on a non-default host/port; defaults to `http://127.0.0.1:8000`.)*

### 2. Run Quality Gates & Unit Tests
```
uv run pytest tests/unit/ -v
uv run ruff check src/ tests/
uv run mypy --strict src/
uv run pyright
npm --prefix frontend run build
npm --prefix frontend run lint
```

### 3. Build Vector Store & Run Golden Evaluation
*(If `data/chroma_db/` is not yet populated, ingest the 8 documents in `data/knowledge_base/` via `POST /api/v1/ingest` after starting the API.)*
```
uv run python -m rag_performance.golden_evaluator --mode baseline
uv run python -m rag_performance.golden_evaluator --mode optimized
```

### 4. Start the FastAPI Backend & React UI
Terminal 1 (FastAPI on `http://127.0.0.1:8000`, interactive docs at `/docs`):
```
uv run python -m rag_performance.api.app
```

Terminal 2 (React UI on `http://localhost:5173`):
```
npm --prefix frontend run dev
```

---

## 11. Limitations & Future Improvements

- **Multi-Source Dense Crowding (`EVAL-010`):** At `k=4`, dense search on `EVAL-010` retrieves `remote_work.pdf` chunks ahead of `it_security.md` (`it_security.md` surfaces at `k=5`). *Future work:* Hybrid BM25 + dense search or query decomposition.
- **Local CPU/RAM Throughput:** Un-cached generation remains bounded by local ~2.24 tokens/sec decoding. *Future work:* GPU offload or hardware-accelerated quantization.
- **Cache Invalidation:** `InMemoryResponseCache` relies on TTL and FIFO eviction rather than watching `data/knowledge_base/`. *Future work:* Corpus-hash invalidation tied to ingestion.
- **Character Context Slicing:** `max_chars_per_chunk=550` slices cleanly by character count. *Future work:* Sentence-boundary-aware compaction.

---

## 12. Technical Documentation (`docs/`)

- [Project Blueprint](docs/Blueprint.md)
- [Architecture and OOP Design](docs/Architecture%20and%20OOP%20Design.md)
- [Observability Architecture](docs/Observability%20Architecture.md)
- [Observability Baseline Report](docs/Observability%20Baseline%20Report.md)
- [Baseline Environment & Configuration](docs/Baseline%20Environment%20%26%20Configuration%20Specification.md)
- [Component-Level Performance Analysis](docs/Component-Level%20Performance%20and%20Token%20Resource%20Analysis.md)
- [Bottleneck Diagnosis & Technical Limitations](docs/Bottleneck%20Diagnosis%20and%20Technical%20Limitation%20Assessment.md)
- [Prioritized Experiment Backlog](docs/Prioritized%20Optimization%20Experiment%20Backlog%20and%20Roadmap.md)
- [Phase 6 Generation Optimization Report](docs/Phase%206%20Generation%20Optimization%20Report.md)
- [Phase 7 RAG Optimization Report](docs/Phase%207%20RAG%20Optimization%20Report.md)
- [Phase 9 Frontend & UI Dashboard Report](docs/Phase%209%20Frontend%20and%20UI%20Dashboard%20Report.md)
- [Phase 10 Evaluation Methodology](docs/Phase%2010%20Evaluation%20Methodology.md)
- [Phase 10 Validation Report](docs/Phase%2010%20Validation%20Report.md)

---

## Author

**AI/ML Engineering Portfolio Project**

AI Engineering project built to demonstrate modern AI application development using production-inspired software engineering practices.

Designed as a portfolio project to showcase end-to-end AI system development, from LLM orchestration and backend APIs to interactive user interfaces and automated testing.