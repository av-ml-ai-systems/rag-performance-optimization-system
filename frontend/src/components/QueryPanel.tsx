// Module: QueryPanel
// Path: frontend/src/components/QueryPanel.tsx
// Purpose: RAG question submission, answer display, telemetry, and citations.
// Description: Connects to POST /api/v1/query via the typed API client,
// rendering answers alongside telemetry and retrieval inspection details.

import { useState } from "react";
import type { FormEvent } from "react";

import { ApiError, submitQuery } from "../api/client";
import type { QueryResponse } from "../api/client";

const SAMPLE_QUESTIONS = [
  "What benefits are available to employees, and who is eligible?",
  "What must an employee do before booking business travel?",
  "What is Northstar Technologies' exact annual revenue?",
];

function formatDuration(ms: number | null): string {
  if (ms === null) {
    return "N/A";
  }
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)} s (${ms.toFixed(0)} ms)`;
  }
  return `${ms.toFixed(2)} ms`;
}

function formatTokenCount(count: number | null): string {
  return count === null ? "N/A" : String(count);
}

export function QueryPanel() {
  const [question, setQuestion] = useState("");
  const [requestId, setRequestId] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const trimmedQuestion = question.trim();
    if (!trimmedQuestion) {
      setErrorMessage("Please enter a non-empty question before submitting.");
      return;
    }

    setIsLoading(true);
    setErrorMessage(null);

    try {
      const response = await submitQuery({
        question: trimmedQuestion,
        request_id: requestId.trim() || null,
      });
      setResult(response);
    } catch (err) {
      if (err instanceof ApiError) {
        setErrorMessage(`API Error (${err.status}): ${err.message}`);
      } else if (err instanceof Error) {
        setErrorMessage(
          `Network Error: Unable to reach FastAPI backend (${err.message}).`
        );
      } else {
        setErrorMessage("An unexpected error occurred.");
      }
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <section className="panel">
      <h2>Ask the Knowledge Base</h2>

      <form onSubmit={handleSubmit} className="query-form">
        <label htmlFor="question-input" className="field-label">
          Question
        </label>
        <textarea
          id="question-input"
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about company policies (travel, benefits, IT security)..."
          disabled={isLoading}
        />

        <div className="form-row">
          <input
            type="text"
            value={requestId}
            onChange={(e) => setRequestId(e.target.value)}
            placeholder="Optional Request ID (auto-generated if blank)"
            disabled={isLoading}
            className="request-id-input"
          />
          <button type="submit" disabled={isLoading} className="primary-btn">
            {isLoading ? "Generating Answer..." : "Submit Query"}
          </button>
        </div>
      </form>

      <div className="sample-row">
        <span className="muted">Try:</span>
        {SAMPLE_QUESTIONS.map((sample) => (
          <button
            key={sample}
            type="button"
            className="sample-btn"
            disabled={isLoading}
            onClick={() => setQuestion(sample)}
          >
            {sample}
          </button>
        ))}
      </div>

      {errorMessage && (
        <div role="alert" className="alert-error">
          {errorMessage}
        </div>
      )}

      {!isLoading && !errorMessage && !result && (
        <div className="empty-state">
          Submit a question above to query the local RAG pipeline.
        </div>
      )}

      {isLoading && (
        <div className="loading-state">
          Retrieving context and generating grounded answer via Ollama...
        </div>
      )}

      {result && !isLoading && (
        <div className="result-stack">
          <div className="answer-card">
            <div className="card-header">
              <h3>Answer</h3>
              <span
                className={
                  result.cache.hit ? "badge badge-hit" : "badge badge-neutral"
                }
              >
                Cache: {result.cache.status.toUpperCase()}
              </span>
            </div>
            <p className="answer-text">{result.answer}</p>
          </div>

          <div className="retrieval-card">
            <h3>Retrieval Inspection &amp; Source Citations</h3>
            {result.cache.hit ? (
              <p className="muted-note">
                Retrieval bypassed — response served directly from cache.
              </p>
            ) : (
              <>
                <div className="retrieval-meta">
                  <span>
                    <strong>Chunks Retrieved:</strong>{" "}
                    {result.retrieval.documents_retrieved} (configured k ={" "}
                    {result.retrieval.k_configured})
                  </span>
                  <span>
                    <strong>Status:</strong> {result.retrieval.status}
                  </span>
                </div>

                {result.sources.length > 0 ? (
                  <div className="sources-row">
                    <span className="metric-label">Cited Sources:</span>
                    {result.sources.map((source) => (
                      <span key={source} className="source-pill">
                        {source}
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="muted-note">
                    No documents met the relevance threshold (0 chunks passed to
                    LLM).
                  </p>
                )}
              </>
            )}
          </div>

          <div className="telemetry-card">
            <h3>Request Telemetry</h3>
            <div className="telemetry-grid">
              <div className="metric-item">
                <span className="metric-label">Request ID</span>
                <span className="metric-value mono">{result.request_id}</span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Total Latency</span>
                <span className="metric-value">
                  {formatDuration(result.total_latency_ms)}
                </span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Generation Latency</span>
                <span className="metric-value">
                  {formatDuration(result.generation_latency_ms)}
                </span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Retrieval Latency</span>
                <span className="metric-value">
                  {formatDuration(result.retrieval.latency_ms)}
                </span>
              </div>
              <div className="metric-item">
                <span className="metric-label">TTFT</span>
                <span className="metric-value">
                  {formatDuration(result.ttft_ms)}
                </span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Cache Lookup</span>
                <span className="metric-value">
                  {formatDuration(result.cache.lookup_latency_ms)}
                </span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Prompt Tokens</span>
                <span className="metric-value">
                  {formatTokenCount(result.tokens.prompt_tokens)}
                </span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Generation Tokens</span>
                <span className="metric-value">
                  {formatTokenCount(result.tokens.generation_tokens)}
                </span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Total Tokens</span>
                <span className="metric-value">
                  {formatTokenCount(result.tokens.total_tokens)}
                </span>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}