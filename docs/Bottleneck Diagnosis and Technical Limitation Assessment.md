# Bottleneck Diagnosis and Technical Limitation Assessment

## 1. Empirical Latency Hierarchy & Cost Isolation
- Tier 1 — Dominant Structural Bottleneck (LLM Generation):
  - Mean Latency: 63,891.86 ms (~63.89 s).
  - Share of Total Runtime: 99.74%.
- Tier 2 — Secondary Operational Cost (Document Retrieval):
  - Mean Latency: 166.65 ms.
  - Share of Total Runtime: 0.26%.
- Tier 3 — Negligible In-Memory Operations (Context, Prompt, & Orchestration):
  - Combined Latency: 0.0807 ms total (< 0.0001%).

## 2. Performance Correlations & Workload Scaling
- Output Tokens vs. Generation Latency (Strong Positive Correlation: r = 0.8066):
  - Generative decoding runs at ~2.24 tokens/sec on local hardware; each 100 output tokens adds ~45 seconds.
- Input Context Size vs. Prefill Cost (Constant Baseline):
  - Input prompt tokens remain bounded (~965 tokens), creating a predictable prefill floor for every query.

## 3. Symptom vs. Structural Cause Diagnosis
- Symptom: Retrieval Latency Spike (EVAL-001 at 854.51 ms):
  - Diagnosis: Transient model lazy-loading (cold start). Does not recur and does not warrant re-engineering.
- Structural Cause: Local Hardware Token Generation Rate (~2.24 tokens/sec):
  - Diagnosis: Permanent hardware constraint of local 3B model inference. Solutions require architectural interventions like caching and streaming.

## 4. Formal Exclusion of Non-Bottleneck Components
- ChromaDB Vector Search: Excluded (0.26% of runtime).
- In-Memory Python Operations (Context/Prompt formatting): Excluded (< 0.0001% of runtime).
- Observability Infrastructure: Excluded (< 0.0001% of runtime).

## 5. Quality-Performance Boundaries & Sentinel Guardrails
- Core Rule: Optimization must never degrade grounding, source attribution, or safety.
- Sentinel Protections:
  - EVAL-003 (Travel): Preserve manager approval details.
  - EVAL-010 (Security): Preserve cross-source retrieval.
  - EVAL-012 (Out-of-Corpus): Preserve refusal instructions.

## 6. Chunking & Embedding Efficiency Audit
- Current Strategy: 1000/200 split, Nomic Embed Text.
- Chunking: 122 chunks total, ~896 chars/chunk (90% density). Highly efficient.
- Embedding Performance: ~0.76s per chunk (92s for whole corpus). Offline batch cost, not a runtime bottleneck.
- Architectural Verdict: No changes recommended for ingestion/chunking. Future efforts remain focused on generation and caching.