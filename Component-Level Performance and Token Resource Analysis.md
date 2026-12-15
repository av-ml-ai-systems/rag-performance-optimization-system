# Component-Level Performance and Token Resource Analysis

## 1. Document Ingestion & Storage Footprint Analysis
- Process Classification: Offline one-time batch operation; decoupled from runtime query processing.
- Corpus Scale: 8 source documents across Markdown, plain text, and PDF formats.
- Chunking Profile:
  - RecursiveCharacterTextSplitter with chunk_size=1000 and chunk_overlap=200.
  - Total chunks generated: 122 chunks.
  - Chunk density: Average of 15.25 chunks per document (min 12 for code_of_conduct.txt, max 19 for expense_reimbursement.pdf).
- Storage Footprint:
  - ChromaDB persistent directory: data/chroma_db/
  - Collection name: rag_knowledge_base
  - Total disk footprint: 3.44 MB (including SQLite metadata and vector index files).
- Runtime Resource Impact: Zero runtime CPU or GPU cost during user query execution; vector store is loaded directly from local disk.

## 2. Retrieval & Vector Search Behavior Analysis
- Metric Sample: 12 evaluation queries (EVAL-001 through EVAL-012)
- Latency Distribution:
  - Overall Mean: 166.65 ms
  - Median: 102.00 ms
  - Minimum: 75.65 ms (EVAL-012)
  - Maximum: 854.51 ms (EVAL-001 cold start)
  - Steady-State Mean (excluding cold start): 104.12 ms (tight range: 75.65 ms to 166.54 ms)
- Parameter k Stability:
  - Configured k=4 produced exactly 4 retrieved chunks for 100% of queries.
  - Zero retrieval dropouts or empty result sets observed.
- Latency Share: Retrieval consumes approximately 0.26% of total end-to-end query time.
- Observed Retrieval Behaviors:
  - Cold-Start Phenomenon: Initial embedding model load in Ollama adds ~750 ms of one-off overhead.
  - Nearest-Neighbor Blindness (EVAL-012): Out-of-corpus queries still retrieve 4 nearest chunks at fast speeds (75.65 ms), demonstrating that dense search always returns top-k neighbors regardless of semantic relevance.
  - Multi-Source Contention (EVAL-010): At k=4, queries spanning two distinct policy domains risk having one domain crowd out the other based on vector distance ranking.

## 3. Context & Prompt Construction Analysis
- Execution Latency Profile:
  - Context Construction: Mean 0.028 ms (median 0.026 ms, min 0.021 ms, max 0.049 ms).
  - Prompt Construction: Mean 0.009 ms (median 0.008 ms, min 0.006 ms, max 0.014 ms).
  - Combined Latency Share: Less than 0.0001% of total request duration.
- Payload Footprint & Stability:
  - Context Size: Mean 4,319.50 characters (tight range: 4,053 to 4,485 characters).
  - Estimated Tokens: Mean ~1,080 tokens (chars // 4).
  - Uniformity: Low standard deviation (146.28 characters), directly driven by fixed k=4 retrieval and uniform 1,000-character chunk sizes.
- Technical Implication for Optimization:
  - In-memory context joining and prompt template rendering do not warrant algorithmic or caching optimization.
  - The architectural significance of context size lies entirely in downstream LLM prefill: feeding ~4,320 characters (~965 tokens) to llama3.2:3b drives initial memory consumption and prompt evaluation compute on the host machine.

## 4. LLM Generation Behavior & Token Resource Analysis
- Model & Runtime: Ollama llama3.2:3b, local CPU/RAM inference, temperature=0.0.
- Latency Distribution:
  - Mean: 63,891.86 ms (~63.89 s)
  - Median: 67,129.98 ms (~67.13 s)
  - Minimum: 29,281.10 ms (~29.28 s on EVAL-011)
  - Maximum: 79,217.30 ms (~79.22 s on EVAL-002)
  - P90: 78,512.16 ms (~78.51 s)
  - Latency Share: 99.74% of total end-to-end RAG query time.
- Token Resource Consumption Profile:
  - Prompt Tokens (Input): Mean 965.33 tokens (stable range: 904 to 1,011 tokens). Represents the fixed prompt prefill cost.
  - Generation Tokens (Output): Mean 146.00 tokens (high variance: 55 to 242 tokens, std dev: 55.43).
  - Total Tokens: Mean 1,111.33 tokens per request (min 1,025 on EVAL-012, max 1,207 on EVAL-008).
- Generation Dynamics & Scaling:
  - Linear Length Dependency: Execution time is strongly correlated with generated output length. Short answers finish in ~30s while detailed answers take ~75-80s.
  - Effective Local Throughput: Averages ~2.24 tokens/second on local workstation hardware (1.37 tok/s on EVAL-012 to 3.24 tok/s on EVAL-008).
  - Prefill vs. Generation Amortization: Fixed prefill overhead of ~965 tokens accounts for lower effective tokens/sec on short-output queries.
- Strategic Implications:
  - Generating fewer, more concise tokens directly reduces wall-clock execution time.
  - Response caching holds massive optimization potential by entirely bypassing the ~64-second LLM inference for repeated queries.
  - Streaming is essential from a user-experience standpoint to eliminate 30-80 seconds of blocking silence.

## 5. Component Latency Contributions & Concentration Analysis
- End-to-End Mean Wall-Clock Latency: 64,058.59 ms (100.0000%)
- Stage Latency Breakdown & Proportions:
  - LLM Generation: 63,891.86 ms (99.7397%)
  - Document Retrieval: 166.65 ms (0.2602%)
  - Context Construction: 0.0281 ms (0.000044%)
  - Prompt Construction: 0.0086 ms (0.000013%)
  - Pipeline & Telemetry Overhead: 0.0440 ms (0.000069%)
- Computational Concentration Insight:
  - Latency is concentrated almost entirely in local model generation (99.74%).
  - The combined total of retrieval, context assembly, prompt construction, and instrumentation overhead is under 170 ms (< 0.27% of total runtime).
  - Python-level in-memory orchestration contributes less than 0.05 ms of overhead, confirming our modular OOP design and telemetry wrappers introduce zero perceptible performance penalty.
- Architectural Mandate for Optimization:
  - Attempting to optimize context assembly or prompt formatting would be premature and inconsequential.
  - Performance optimization efforts in subsequent phases must focus strictly on the LLM generation stage (streaming TTFT, response caching, and prompt/context token compression).

## 2.1 Retrieval k-Sensitivity & Multi-Source Coverage Findings (EXP-06)
- Empirical Test on Multi-Source Sentinel EVAL-010:
  - k = 2, 3, 4: Retrieved 100% remote_work.pdf chunks. it_security.md was entirely crowded out of the top results due to vector distance ranking.
  - k = 5: Successfully captured it_security.md as the 5th chunk.
- Architectural Implication:
  - Lowering top-k below 4 to save prompt tokens introduces an unacceptable risk of source starvation on multi-policy queries. 
  - Validates that top-k cannot be reduced without compromising factual coverage on cross-document synthesis tasks.