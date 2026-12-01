# Prioritized Optimization Experiment Backlog and Roadmap

## 1. Core Optimization Hypotheses
- Hypothesis 1 (Response Caching - Repeated Queries):
  - Premise: Identical user queries incur the full ~64-second generation pipeline redundantly.
  - Testable Statement: Introducing an in-memory/persistent query response cache will reduce end-to-end latency from ~64,000 ms to < 10 ms and eliminate token consumption entirely (0 tokens) on cache hits.
- Hypothesis 2 (Streaming TTFT - Perceived Responsiveness):
  - Premise: Blocking execution forces users to wait 30–80 seconds before seeing any text.
  - Testable Statement: Activating streaming generation will reduce Time to First Token (TTFT) from a ~64-second blocking delay to < 2,500 ms (prefill + first token), improving perceived responsiveness without affecting total token generation time or answer accuracy.
- Hypothesis 3 (Context Reduction - Prefill Optimization):
  - Premise: A fixed context of 4 chunks injects ~4,320 characters (~965 prompt tokens) into every query regardless of necessity.
  - Testable Statement: Optimizing chunk size or trimming redundant context will reduce average prompt tokens from ~965 to < 650 tokens, reducing host prefill compute while preserving required facts.
- Hypothesis 4 (Concise Generation - Output Token Reduction):
  - Premise: Generation duration scales linearly with output length (r = 0.8066, ~2.24 tokens/sec).
  - Testable Statement: Refining prompt instructions to demand concise, direct bullet points will reduce average generated tokens from 146 to < 90 tokens, shaving 20–25 seconds off wall-clock latency while preserving all material facts.

## 2. Candidate Techniques Evaluation (Impact vs. Complexity)
- Technique 1 — Response Caching:
  - Expected Impact: Massive (>99.9% latency reduction on hits; 0 tokens consumed).
  - Implementation Complexity: Low-to-Moderate (decoupled cache interface, key hashing, and in-memory store).
  - Architectural Verdict: Essential candidate for Phase 6.
- Technique 2 — Streaming Generation (TTFT):
  - Expected Impact: High for user-perceived responsiveness (<2.5s TTFT vs. 64s blocking).
  - Implementation Complexity: Low (streaming mechanism already validated in Phase 4).
  - Architectural Verdict: Essential candidate for Phase 6.
- Technique 3 — Output Token Capping & Concise Prompting:
  - Expected Impact: High (saving 50 generated tokens reduces wall-clock time by ~22 seconds).
  - Implementation Complexity: Very Low (prompt instruction tuning in PromptBuilder).
  - Architectural Verdict: High-priority candidate for Phase 6.
- Technique 4 — Context Trimming & Chunking Tuning:
  - Expected Impact: Moderate (reduces prefill token budget by ~30–40%; minor latency reduction on CPU).
  - Implementation Complexity: Moderate (risk of regressing multi-source retrieval like EVAL-010).
  - Architectural Verdict: Candidate for Phase 7 (RAG Optimization).
- Technique 5 — Model Replacement / Routing:
  - Expected Impact: Moderate (faster generation, but high risk of hallucination or degradation on complex queries).
  - Implementation Complexity: High (multi-model configuration and evaluation overhead).
  - Architectural Verdict: Deferred; keep llama3.2:3b as stable baseline.

## 3. Trade-Off Analysis: Gains, Savings, Risks, and Regression Checks
- Candidate 1 — Response Caching (Phase 6):
  - Expected Latency Gain: Drops from ~64,000 ms to < 10 ms (>99.9% gain on cache hits).
  - Expected Token Savings: 100% token elimination on cache hits (0 prompt, 0 generation tokens).
  - Potential Quality Risk: Stale answers if the underlying knowledge base is updated.
  - Required Regression Checks: Cache key normalization check, cache miss delegation to RAG pipeline, and cache invalidation verification.
- Candidate 2 — Streaming Generation & TTFT (Phase 6):
  - Expected Latency Gain: Perceived user responsiveness (TTFT) drops from ~64 s blocking to < 2.5 s. Total wall-clock completion time remains ~64 s.
  - Expected Token Savings: 0 tokens saved (model generates identical completion text).
  - Potential Quality Risk: Zero quality risk (same model decoding loop).
  - Required Regression Checks: Verify accumulated streaming text matches blocking response character-for-character.
- Candidate 3 — Concise Prompting & Output Token Capping (Phase 6):
  - Expected Latency Gain: ~20–25 second reduction in total request latency.
  - Expected Token Savings: ~50–60 generation tokens saved per query (~35–40% reduction in output tokens).
  - Potential Quality Risk: Answer incompleteness or omission of mandatory conditions.
  - Required Regression Checks: Mandatory verification of sentinel EVAL-003 (travel approval requirements must remain complete) and sentinel EVAL-012 (out-of-corpus refusal must not hallucinate).
- Candidate 4 — Context Trimming & Chunk Parameter Tuning (Phase 7):
  - Expected Latency Gain: Modest prefill compute reduction (~1–2 seconds).
  - Expected Token Savings: ~300–400 prompt tokens saved per query (~35% prefill token reduction).
  - Potential Quality Risk: Dropping required chunks for multi-topic queries.
  - Required Regression Checks: Mandatory verification of sentinel EVAL-010 (cross-source retrieval for IT security and remote work must be preserved) and source coverage checks across all 11 answerable queries.

## 4. Prioritized Experimental Backlog (Phases 6 & 7)

### Phase 6 — LLM & Generation Optimization (Primary Focus)
- Experiment 1 (EXP-01) — Response Caching:
  - Sequence: First.
  - Priority: Highest (P0).
  - Target: Bypass 99.74% of latency on repeated queries.
  - Deliverable: Modular ResponseCache component integrated via dependency injection.
- Experiment 2 (EXP-02) — Streaming Generation & TTFT:
  - Sequence: Second.
  - Priority: High (P1).
  - Target: Drop perceived responsiveness (TTFT) from ~64 s to < 2.5 s on cache misses.
  - Deliverable: End-to-end streaming query pipeline with active TTFT telemetry.
- Experiment 3 (EXP-03) — Output Token Capping & Concise Prompting:
  - Sequence: Third.
  - Priority: High (P1).
  - Target: Shave 20–25 s off full generation runs by trimming ~50 output tokens.
  - Deliverable: Validated concise prompt template preserving all material facts.

### Phase 7 — RAG & Retrieval Optimization (Secondary Focus)
- Experiment 4 (EXP-04) — Context Trimming & Dynamic Budgeting:
  - Sequence: Fourth.
  - Priority: Medium (P2).
  - Target: Reduce prompt prefill token budget by ~35% without losing facts.
- Experiment 5 (EXP-05) — Chunk Size Sensitivity:
  - Sequence: Fifth.
  - Priority: Medium-Low (P3).
  - Target: Test retrieval sensitivity on multi-source sentinel EVAL-010.

## 5. Experimental Reference Baselines & Acceptance Protocol

### Frozen Baseline Reference (Control Group)
- Total Request Latency: Mean 64,058.59 ms (~64.06 s), median 67,242.75 ms (~67.24 s).
- LLM Generation Latency: Mean 63,891.86 ms (~63.89 s; 99.74% of total time).
- Document Retrieval Latency: Median 102.00 ms (mean 166.65 ms).
- Token Consumption: Mean 965.33 prompt tokens, 146.00 generation tokens, 1,111.33 total tokens.
- TTFT: None (unobservable in blocking baseline).

### Acceptance Criteria Framework (Keep or Reject)
- Criterion 1 — Statistically Significant Improvement: The candidate must achieve a measurable, repeatable improvement against the frozen baseline on its targeted metric.
- Criterion 2 — Zero Behavioral & Factual Regressions:
  - Answers must remain strictly grounded in retrieved context.
  - EVAL-003 must retain mandatory travel approval details.
  - EVAL-010 must preserve cross-source retrieval.
  - EVAL-012 must explicitly decline to answer without fabricating facts.
- Criterion 3 — Clean Architectural Boundaries: Optimization components (such as caching or streaming adapters) must be injected via interfaces, keeping core RAG pipeline classes loosely coupled and testable in isolation.
- Criterion 4 — Documented Outcome: Every experiment must document its hypothesis, measurements, quality trade-offs, and final KEEP or REJECT decision.