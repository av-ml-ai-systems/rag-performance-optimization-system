# Context Token Efficiency & Model Strategy Evaluation

## 1. Context Trimming Evaluation (Strategy B: Chunk Character Budgeting)
- Objective: Reduce prompt prefill tokens from ~965 tokens down to < 650 tokens without sacrificing multi-source retrieval capability.
- Strategy: Implemented `max_chars_per_chunk=550` in `ContextBuilder`, preserving all k=4 retrieved sources while capping individual chunk bloat.
- Empirical Results (EVAL-001):
  - Context Size: 4,053 chars -> 2,813 chars (30.6% reduction).
  - Prompt Tokens: 904 tokens -> 644 tokens (Met target < 650 tokens).
  - Generation Latency: 76.87 s -> 49.25 s (27.62 s savings).
- Empirical Results (EVAL-010 Multi-Source Sentinel):
  - Context Size: 4,485 chars -> 2,794 chars.
  - Prompt Tokens: 1005 tokens -> 660 tokens.
  - Generation Latency: 65.28 s -> 35.50 s (29.78 s savings).
  - Quality Validation: Successfully synthesized multi-policy requirements across sources without information starvation.

## 2. Formal Model Strategy Evaluation
- Evaluated Alternative: Upgrading to Llama 3 8B or introducing dynamic model routing.
- Hardware Constraints: Local host with 16 GB RAM running Ollama and ChromaDB concurrently.
- Decision: RETAIN `llama3.2:3b` as the stable baseline model.
- Technical Justification:
  - 8B parameter models impose severe memory pressure on a 16 GB RAM machine during concurrent vector embedding and generation tasks.
  - Sub-3B models suffer from severe instruction-following regression on sentinel EVAL-003 (travel approval completeness) and EVAL-012 (refusal accuracy).
  - llama3.2:3b represents the optimal trade-off frontier for local RAG performance engineering within project hardware boundaries.

## 3. Architectural Trade-offs: Context Reduction, Prefill Compute, and Coverage
- Context Size vs. Information Coverage:
  - Trade-off: Capping chunks at 550 characters successfully reduced prompt tokens below 650 while preserving multi-source synthesis on EVAL-010. Pushing limits below 300 characters introduces severe risk of clipping boundary conditions required by EVAL-003.
- Prefill Compute vs. Generation Latency:
  - Trade-off: Lowering prefill token volume directly reduces prompt evaluation time and correlates with faster overall completion. Combining context budgeting (EXP-04) with concise prompting (EXP-03) reduced total latency on benchmark queries from ~65–76 seconds down to ~35–49 seconds.