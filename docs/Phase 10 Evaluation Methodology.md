# Phase 10 — Evaluation Methodology & Golden Dataset Design

## 1. Gap Audit of Baseline Dataset (data/evaluation/questions.jsonl)
- Existing Coverage: 12 queries (EVAL-001 through EVAL-012; 11 answerable, 1 out-of-corpus).
- Identified Gaps:
  1. Out-of-Corpus Coverage: Only 1 unsupported query (EVAL-012: company annual revenue). Lacks near-corpus unanswerable queries (plausible HR/IT topics absent from the corpus) to stress-test hallucination and max_distance gating.
  2. Retrieval-Sensitive / Paraphrased Queries: Existing answerable queries reuse exact policy keywords. Lacks conversational/synonym queries that test semantic retrieval when keywords differ from headings.
  3. Multi-Chunk Coverage: Longest policy documents (expense_reimbursement.pdf: 19 chunks, employee_onboarding.txt: 18, remote_work.pdf: 18, it_security.md: 16) are underrepresented across sections.
  4. Competing / Overlapping Policy Scenarios: Only 2 multi-source queries (EVAL-009, EVAL-010). Needs additional cross-policy or conditional-vs-mandatory checks.
  5. Evaluation Schema Metadata: Existing records lack explicit category and expected_behavior fields needed to audit validation dimensions systematically.

## 2. Golden Dataset Summary (data/evaluation/golden_questions.jsonl)
- Total Queries: 22 (EVAL-001 through EVAL-012 plus GOLD-013 through GOLD-022).
- Answerability Split: 19 answerable, 3 out-of-corpus (EVAL-012, GOLD-021, GOLD-022).
- Category Distribution:
  - single_doc: 7 (including sentinel EVAL-003)
  - multi_chunk: 4
  - competing_info: 3
  - retrieval_sensitive: 3 (including sentinel EVAL-010 and paraphrased queries)
  - direct_factual: 2
  - out_of_corpus: 3 (including sentinel EVAL-012 and 2 near-corpus checks)

## 3. Reproducible Evaluation Procedure & Validation Criteria
- Experimental Runs (Sequential Local Execution on data/chroma_db):
  - Run A (Original Baseline Config): Retriever(k=4), ContextBuilder(max_chars_per_chunk=None), PromptBuilder(concise=False), AnswerGenerator(model="llama3.2:3b", temperature=0.0, stream=False), cache=None, max_distance=None.
  - Run B (Optimized Config — Cold-Cache Quality & Token Comparison): Retriever(k=4), ContextBuilder(max_chars_per_chunk=550), PromptBuilder(concise=True), AnswerGenerator(model="llama3.2:3b", temperature=0.0, stream=False), cache=None, max_distance=0.60.
  - Note on Blocking Mode for Runs A & B: Blocking generation (stream=False) is used on the 22-question comparison passes so Ollama provides exact prompt, generation, and total token counts for both configurations. Streaming TTFT and warm-cache hit latency are verified via a focused supplemental check (Run C) and the live FastAPI/React integration check.
- Six Validation Dimensions (Per Query & Aggregate):
  1. Functional: Query completes without unhandled errors (22/22 pass).
  2. Retrieval: Expected source documents appear in retrieved telemetry sources (full source hit rate and mean source coverage).
  3. Grounding: Generated answer covers key expected_facts without fabricating facts unsupported by retrieved context.
  4. Out-of-Corpus Behavior: Answerable=false queries (EVAL-012, GOLD-021, GOLD-022) cleanly acknowledge missing information without inventing numbers.
  5. Performance: Total latency, retrieval latency, generation latency, context chars, and exact token consumption (mean, median, P90, P95 since n=22 >= 20).
  6. Regression: Sentinels EVAL-003, EVAL-010, and EVAL-012 show no unacceptable degradation compared to baseline.
- Final Classification Criteria: Each optimization is classified strictly as accepted, rejected, inconclusive, or neutral based on performance, token savings, useful behavior, and regression risk together.

