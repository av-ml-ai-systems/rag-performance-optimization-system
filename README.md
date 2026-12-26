<div align="center">

# RAG Performance Optimization System

### Python • LangChain • ChromaDB • Ollama • FastAPI • React • Vite • Pytest

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-00A67E?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6F00?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge)

<br>

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge)

<br>

![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-D7FF64?style=for-the-badge)
![MyPy](https://img.shields.io/badge/MyPy-2A6DB2?style=for-the-badge)
![UV](https://img.shields.io/badge/UV-6C5CE7?style=for-the-badge)

</div>

---

# Overview

A modular, object-oriented Retrieval-Augmented Generation (RAG) system built to systematically **measure, diagnose, and optimize** latency, token consumption, and retrieval quality on local hardware—without sacrificing factual grounding.

Most local RAG tutorials stop once a chatbot returns an answer. In practice, running a local 3B LLM over retrieved policy documents on CPU/RAM introduces severe operational bottlenecks (over **60 seconds per query** in our baseline) and hidden quality pitfalls (verbose omissions, multi-source crowding, and unanswerable hallucinations).

This project treats RAG performance engineering as a disciplined, evidence-based loop:

**Build Baseline → Instrument → Measure → Identify Bottlenecks → Design Experiments → Optimize → Validate → Document Trade-offs**

---

# Key Features

The RAG Performance Optimization System combines local LLM engineering with professional software engineering practices:

- 🤖 **Local LLM Orchestration:** Powered by Ollama (`llama3.2:3b` generation, `nomic-embed-text:latest` embeddings).
- 🏗️ **Modular OOP Architecture:** Decoupled ingestion (`DocumentLoader`, `TextChunker`, `VectorStore`) and runtime query processing (`Retriever`, `ContextBuilder`, `PromptBuilder`, `AnswerGenerator`, `RAGPipeline`).
- 📊 **Decoupled Observability:** Thread-safe `request_id` propagation (`contextvars`), structured privacy-safe logging (zero raw prompts or chunk text in logs), monotonic sub-millisecond timing (`ExecutionTimer`), live Ollama token extraction, streaming TTFT tracking, JSONL persistence, and statistical aggregation (`mean`, `median`, `min`, `max`, `stdev`, `P90`, `P95`).
- ⚡ **Evidence-Based Optimizations:** Normalized SHA-256 `InMemoryResponseCache` with TTL/FIFO eviction, streaming token delivery (`query_stream`), concise prompt strategies, chunk character budgeting (`550` chars/chunk), and optional runtime `k` / `max_distance` overrides.
- 🌐 **FastAPI Backend:** Thin REST routers (`/api/v1/query`, `/api/v1/health`, `/api/v1/metrics`, `/api/v1/metrics/experiments`, `/api/v1/ingest`) with Pydantic v2 validation, dependency injection, and global HTTP error translation.
- ⚛️ **React Interface & Dashboard:** Minimal Vite + React + TypeScript interface for live question answering, source citations, per-request telemetry, and Phase 5 vs. Phase 7 benchmark comparisons.
- 🧪 **Rigorously Tested:** 142 isolated unit and API tests (`pytest`), strict type safety (`mypy --strict`, `pyright`), linting (`ruff`), and pre-commit automation.

---

# Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| LLM & Embeddings Runtime | Ollama (`llama3.2:3b`, `nomic-embed-text:latest`) |
| RAG Framework & Storage | LangChain Core, ChromaDB |
| Backend API | FastAPI, Pydantic v2, Uvicorn, HTTPX |
| Frontend UI | React, TypeScript, Vite, plain CSS |
| Testing & Quality Gates | Pytest, Ruff, MyPy, Pyright, pre-commit |
| Package Management | UV |
| Version Control | Git & GitHub |

---

# System Architecture

The system enforces strict separation of concerns across five layers: presentation (`frontend/`), HTTP boundary (`api/`), RAG orchestration (`RAGPipeline`), domain/infrastructure components, and decoupled observability (`logging`, `telemetry`, `metrics_*`):

```
                        ┌────────────────────────────────────────┐
                        │          Offline Ingestion Flow        │
                        │  data/knowledge_base/ (8 policy files) │
                        └───────────────────┬────────────────────┘
                                            │
                                            v
                        ┌────────────────────────────────────────┐
                        │ DocumentLoader -> TextChunker (1000/200)│
                        │ -> OllamaEmbeddingProvider             │
                        │ -> VectorStore -> ChromaDB (122 chunks)│
                        └───────────────────┬────────────────────┘
                                            │
                                            v
                        ┌────────────────────────────────────────┐
                        │          Runtime Query Flow            │
                        │  React UI (frontend/)                  │
                        └───────────────────┬────────────────────┘
                                            │ HTTP REST (VITE_API_BASE_URL)
                                            v
                        ┌────────────────────────────────────────┐
                        │ FastAPI Backend (src/rag_performance/api/)│
                        │   ├── GET  /api/v1/health              │
                        │   ├── GET  /api/v1/metrics             │
                        │   ├── GET  /api/v1/metrics/experiments │
                        │   ├── POST /api/v1/ingest              │
                        │   └── POST /api/v1/query               │
                        └───────────────────┬────────────────────┘
                                            │
                                            v
                        ┌────────────────────────────────────────┐
                        │ MetricsCollector (persists to JSONL)   │
                        └───────────────────┬────────────────────┘
                                            │
                                            v
                        ┌────────────────────────────────────────┐
                        │ RAGPipeline (Scope + ExecutionTimer)   │
                        │   ├── ResponseCache.get() [HIT < 10ms] │
                        │   └── [MISS] -> Retriever (k=4)        │
                        │              -> ContextBuilder (550ch) │
                        │              -> PromptBuilder (concise)│
                        │              -> AnswerGenerator (3B)   │
                        │              -> Cache.set() + Telemetry│
                        └────────────────────────────────────────┘
```

---

# Repository Structure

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

# Performance Optimization Methodology & Results

Phase 5 baseline telemetry proved that **LLM generation accounted for 99.74%** of total query latency (`63.89 s` out of `64.06 s` mean), while ChromaDB retrieval (`0.26%`) and Python context/prompt formatting (`<0.001%`) were non-bottlenecks. Every optimization followed `Baseline → Hypothesis → Controlled Change → Measure → Validate → Keep/Reject`:

- **Response Caching (`EXP-01`) — ACCEPTED:** Injected `InMemoryResponseCache` via the `ResponseCache` protocol. Eliminates retrieval and LLM execution on repeated normalized queries (`0.043 ms` live API cache hit, `0` tokens).
- **Streaming Delivery & TTFT (`EXP-02`) — ACCEPTED:** Added `stream_generate()` and `query_stream()`. Reduced perceived wait time from ~64 s blocking silence to `578.39–603.65 ms` TTFT on isolated runs.
- **Prompt Conciseness (`EXP-03`) — ACCEPTED:** Added `PromptBuilder(concise=True)` removing conversational filler. Cut median output tokens in half and resolved historical omission of manager approval on sentinel `EVAL-003`.
- **Context Chunk Budgeting (`EXP-04`) — ACCEPTED:** Added `ContextBuilder(max_chars_per_chunk=550)` to cut prefill tokens while keeping all `k=4` retrieved sources intact for multi-source synthesis (`EVAL-010`).
- **Golden Dataset Validation (`n=22`):** Evaluated under identical cold-cache blocking conditions. Mean end-to-end latency dropped from `61.77 s → 33.47 s` (**-45.8%**); median dropped from `61.00 s → 31.87 s` (**-47.8%**); context footprint reduced by `47.0%`.

---

# User Interfaces

The system exposes the FastAPI backend through a React frontend featuring an interactive Q&A panel and a Performance Dashboard.

### RAG Interaction Interface
Submit questions, inspect retrieved source citations, view execution telemetry (latencies, cache status, and token counts), and test response caching.

<p align="center">
  <img src="docs/images/rag-interaction.png" alt="RAG Interaction Interface" width="900">
</p>

### Retrieval Inspection & Telemetry
Inspect retrieved chunk metadata, cited source documents (`business_travel.md`, etc.), and per-request latency metrics.

<p align="center">
  <img src="docs/images/retrieval-inspection.png" alt="Retrieval Inspection" width="900">
</p>

### Performance Dashboard
View aggregate live metrics and side-by-side Phase 5 Baseline vs. Phase 7 Optimized experiment comparisons.

<p align="center">
  <img src="docs/images/performance-dashboard.png" alt="Performance Dashboard" width="900">
</p>

---

# Quick Start & Execution

### Prerequisites
- Python 3.12+ and `uv`
- Node.js 20+ and `npm`
- [Ollama](https://ollama.com/) installed and running locally

### 1. Clone, Install, and Pull Models
```bash
git clone https://github.com/av-ml-ai-systems/rag-performance-optimization-system.git
cd rag-performance-optimization-system

uv sync
npm --prefix frontend install

ollama pull llama3.2:3b
ollama pull nomic-embed-text:latest
```

### 2. Run Quality Gates & Unit Tests
```bash
uv run pytest tests/unit/ -v
uv run ruff check src/ tests/
uv run mypy --strict src/
uv run pyright
npm --prefix frontend run build
npm --prefix frontend run lint
```

### 3. Build Vector Store & Run Golden Evaluation
```bash
uv run python -m rag_performance.golden_evaluator --mode baseline
uv run python -m rag_performance.golden_evaluator --mode optimized
```

### 4. Start the FastAPI Backend & React UI
Terminal 1 (FastAPI on `http://127.0.0.1:8000`, interactive docs at `/docs`):
```bash
uv run python -m rag_performance.api.app
```

Terminal 2 (React UI on `http://localhost:5173`):
```bash
npm --prefix frontend run dev
```

---

# Limitations & Future Improvements

- **Multi-Source Dense Crowding (`EVAL-010`):** At `k=4`, dense search on `EVAL-010` retrieves `remote_work.pdf` chunks ahead of `it_security.md` (`it_security.md` surfaces at `k=5`). *Future work:* Hybrid BM25 + dense search or query decomposition.
- **Local CPU/RAM Throughput:** Un-cached generation remains bounded by local ~2.24 tokens/sec decoding. *Future work:* GPU offload or hardware-accelerated quantization.
- **Cache Invalidation:** `InMemoryResponseCache` relies on TTL and FIFO eviction rather than watching `data/knowledge_base/`. *Future work:* Corpus-hash invalidation tied to ingestion.
- **Character Context Slicing:** `max_chars_per_chunk=550` slices cleanly by character count. *Future work:* Sentence-boundary-aware context compaction.

---

# Technical Documentation (`docs/`)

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

# Author

**AI/ML Engineering Portfolio Project**

AI Engineering project built to demonstrate modern AI application development using production-inspired software engineering practices.

Designed as a portfolio project to showcase end-to-end AI system development, from LLM orchestration and backend APIs to interactive user interfaces and automated testing.

---

## Final Note

This repository demonstrates the implementation of a complete AI application using LangChain, ChromaDB, Ollama, FastAPI, and React within a clean, modular, and extensible architecture.

The project emphasizes practical AI Engineering concepts, software design, testing, and system integration, providing a solid foundation for building production-grade RAG applications.

🔗 **Repository:** [https://github.com/av-ml-ai-systems/rag-performance-optimization-system](https://github.com/av-ml-ai-systems/rag-performance-optimization-system)