# Experiment Report: EXP-08 — Distance-Threshold Filtering & Relevance Gating

## 1. Objective & Hypothesis
- Hypothesis: Applying an empirical distance threshold (max_distance = 0.60) will preserve all valid context chunks (distances 0.28–0.58) on answerable queries while filtering out noisy chunks (distances 0.63–0.74) on unanswerable queries, eliminating ~970 tokens of irrelevant context.
- Target Bottleneck: Retrieval-context boundary noise and wasteful prefill compute on out-of-corpus queries.

## 2. Implementation Summary
- Components: VectorStore.similarity_search() and Retriever.retrieve() updated to support optional max_distance parameter, utilizing similarity_search_with_score() under the hood.
- Threshold Selected: max_distance = 0.60 based on empirical separation between valid queries (<= 0.55) and unanswerable queries (>= 0.63).

## 3. Empirical Results
- Answerable Queries (EVAL-001, EVAL-003, EVAL-010): Retained 100% of required policy chunks (distances <= 0.54) with zero information loss.
- Noise Pruning (EVAL-011): Successfully filtered out the 4th boilerplate header chunk (distance 0.6179) while preserving the 3 core policy chunks, saving ~250 prefill tokens.
- Out-of-Corpus Refusal (EVAL-012): Filtered out all 4 irrelevant chunks (distances 0.63–0.74), reducing retrieved documents from 4 to 0 in under 100 ms.

## 4. Architectural Decision
- Decision: KEEP. Distance-threshold filtering successfully eliminates context noise and prevents wasteful LLM prefill on out-of-corpus questions without degrading factual answer grounding.