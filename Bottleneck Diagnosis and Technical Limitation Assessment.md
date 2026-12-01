# Bottleneck Diagnosis and Technical Limitation Assessment

## 1. Empirical Latency Hierarchy & Cost Isolation
- Tier 1 — Dominant Structural Bottleneck (LLM Generation):
  - Mean Latency: 63,891.86 ms (~63.89 s).
  - Share of Total Runtime: 99.74%.
  - Architectural Impact: Generation latency is the sole structural impediment to system responsiveness. Any optimization that does not address model inference will fail to produce noticeable end-to-end gains.
- Tier 2 — Secondary Operational Cost (Document Retrieval):
  - Mean Latency: 166.65 ms (steady-state mean: 104.12 ms; median: 102.00 ms).
  - Share of Total Runtime: 0.26%.
  - Architectural Impact: Vector search in ChromaDB is two orders of magnitude faster than generation. It represents a necessary operational cost that is already sub-second and predictable.
- Tier 3 — Negligible In-Memory Operations (Context, Prompt, & Orchestration):
  - Context Construction: Mean 0.0281 ms (< 0.0001%).
  - Prompt Construction: Mean 0.0086 ms (< 0.0001%).
  - Pipeline & Telemetry Overhead: Mean 0.0440 ms (< 0.0001%).
  - Combined Tier 3 Latency: 0.0807 ms total.
  - Architectural Impact: In-memory string operations in Python contribute zero perceptible latency. Optimizing string manipulation would yield no measurable real-world improvement.

## 2. Performance Correlations & Workload Scaling
- Output Tokens vs. Generation Latency (Strong Positive Correlation: r = 0.8066):
  - Empirical proof that wall-clock generation time is tightly coupled to completion length.
  - Generative decoding on local hardware runs at ~2.24 tokens/sec, meaning each additional 100 output tokens adds ~45 seconds of generation time.
- Input Context Size vs. Prefill Cost (Constant Baseline):
  - Input prompt tokens remained tightly bounded (mean 965.33 tokens, min 904, max 1,011).
  - This establishes a predictable, fixed computational floor (prefill phase) that every query must incur before token decoding begins.

## 3. Symptom vs. Structural Cause Diagnosis
- Symptom: Evolving Retrieval Latency Spike (EVAL-001 at 854.51 ms):
  - Initial embedding retrieval on EVAL-001 showed an 8x latency increase compared to steady-state queries (~104 ms).
  - Diagnosis: A transient symptom of model lazy-loading (cold start) during the first Ollama embedding execution. It does not recur on subsequent warm queries and does not warrant architectural re-engineering.
- Structural Cause: Local Hardware Token Generation Rate (~2.24 tokens/sec):
  - The core 64-second average query duration stems from the underlying CPU/RAM inference speed of the local 3B model decoding loop.
  - Diagnosis: A permanent structural limitation of local unaccelerated LLM execution. Solving this requires architectural interventions (such as caching identical queries or improving perceived responsiveness via streaming) rather than minor configuration tweaks.

saved, let's continue