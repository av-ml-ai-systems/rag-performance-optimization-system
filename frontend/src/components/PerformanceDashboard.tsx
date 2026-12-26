// Module: PerformanceDashboard
// Path: frontend/src/components/PerformanceDashboard.tsx
// Purpose: Performance and experiment results dashboard component.
// Description: Consumes GET /api/v1/metrics and GET /api/v1/metrics/experiments
// dynamically to render live API telemetry and benchmark comparisons.

import { useEffect, useState } from "react";
import { ApiError, fetchExperiments, fetchMetrics } from "../api/client";
import type {
  MetricsReportResponse,
  ExperimentBenchmarksResponse,
  MetricSummary,
} from "../api/client";

function formatMs(val: number | null): string {
  if (val === null || val === undefined) return "N/A";
  if (val >= 1000) return `${(val / 1000).toFixed(2)} s`;
  return `${val.toFixed(2)} ms`;
}

function formatInt(val: number | null): string {
  if (val === null || val === undefined) return "N/A";
  return Math.round(val).toLocaleString();
}

export function PerformanceDashboard() {
  const [liveMetrics, setLiveMetrics] = useState<MetricsReportResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentBenchmarksResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"live" | "experiments">("live");

  useEffect(() => {
    let cancelled = false;

    async function loadDashboardData() {
      setIsLoading(true);
      setErrorMessage(null);
      try {
        const [metricsData, expData] = await Promise.all([
          fetchMetrics(),
          fetchExperiments(),
        ]);
        if (!cancelled) {
          setLiveMetrics(metricsData);
          setExperiments(expData);
        }
      } catch (err) {
        if (!cancelled) {
          if (err instanceof ApiError) {
            setErrorMessage(`API Error (${err.status}): ${err.message}`);
          } else if (err instanceof Error) {
            setErrorMessage(`Network Error: Unable to fetch dashboard data (${err.message}).`);
          } else {
            setErrorMessage("An unexpected error occurred while loading telemetry.");
          }
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    void loadDashboardData();
    return () => {
      cancelled = true;
    };
  }, []);

  if (isLoading) {
    return (
      <section className="panel">
        <h2>Performance Dashboard</h2>
        <div className="loading-state">Loading telemetry and experiment comparisons...</div>
      </section>
    );
  }

  if (errorMessage) {
    return (
      <section className="panel">
        <h2>Performance Dashboard</h2>
        <div role="alert" className="alert-error">{errorMessage}</div>
      </section>
    );
  }

  return (
    <section className="panel dashboard-panel">
      <div className="dashboard-header">
        <h2>Performance Dashboard &amp; Experiment Results</h2>
        <div className="tab-row">
          <button
            type="button"
            className={`tab-btn ${activeTab === "live" ? "active" : ""}`}
            onClick={() => setActiveTab("live")}
          >
            Live API Metrics
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "experiments" ? "active" : ""}`}
            onClick={() => setActiveTab("experiments")}
          >
            Phase 5 vs Phase 7 Comparisons
          </button>
        </div>
      </div>

      {activeTab === "live" && liveMetrics && (
        <div className="dashboard-content">
          <div className="summary-cards-row">
            <div className="summary-card">
              <span className="summary-title">Total Requests</span>
              <span className="summary-number">{liveMetrics.requests.total}</span>
            </div>
            <div className="summary-card">
              <span className="summary-title">Successful</span>
              <span className="summary-number text-success">{liveMetrics.requests.successful}</span>
            </div>
            <div className="summary-card">
              <span className="summary-title">Failed</span>
              <span className="summary-number text-danger">{liveMetrics.requests.failed}</span>
            </div>
          </div>

          {liveMetrics.requests.total === 0 ? (
            <div className="empty-state">
              No live API queries recorded yet. Submit a query in the Ask tab to populate live metrics.
            </div>
          ) : (
            <div className="metrics-table-container">
              <h3>Latency &amp; Token Statistics</h3>
              <table className="metrics-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Count</th>
                    <th>Mean</th>
                    <th>Median</th>
                    <th>Min</th>
                    <th>Max</th>
                    <th>P90</th>
                    <th>P95</th>
                  </tr>
                </thead>
                <tbody>
                  <MetricRow label="Total Latency" summary={liveMetrics.latencies_ms.total} isMs />
                  <MetricRow label="Retrieval Latency" summary={liveMetrics.latencies_ms.retrieval} isMs />
                  <MetricRow label="Generation Latency" summary={liveMetrics.latencies_ms.generation} isMs />
                  <MetricRow label="TTFT (Streaming)" summary={liveMetrics.latencies_ms.ttft} isMs />
                  <MetricRow label="Prompt Tokens" summary={liveMetrics.tokens.prompt_tokens} />
                  <MetricRow label="Generation Tokens" summary={liveMetrics.tokens.generation_tokens} />
                  <MetricRow label="Total Tokens" summary={liveMetrics.tokens.total_tokens} />
                  <MetricRow label="Context Chars" summary={liveMetrics.context.context_size_chars} />
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {activeTab === "experiments" && experiments && (
        <div className="dashboard-content">
          <p className="muted-note">
            Comparison between the frozen Phase 5 Baseline (no cache, blocking generation, full 1000-char chunks) 
            and the Phase 7 Fully Optimized System (response caching, streaming TTFT, concise prompts, 550-char chunk budgeting, max_distance gating).
          </p>

          <div className="comparison-grid">
            <ComparisonCard
              title="Phase 5 Baseline"
              report={experiments.baseline}
              badgeClass="badge-neutral"
            />
            <ComparisonCard
              title="Phase 7 Fully Optimized"
              report={experiments.optimized}
              badgeClass="badge-hit"
            />
          </div>
        </div>
      )}
    </section>
  );
}

interface MetricRowProps {
  label: string;
  summary: MetricSummary;
  isMs?: boolean;
}

function MetricRow({ label, summary, isMs = false }: MetricRowProps) {
  const format = isMs ? formatMs : formatInt;
  return (
    <tr>
      <td className="metric-name">{label}</td>
      <td>{summary.count}</td>
      <td>{format(summary.mean)}</td>
      <td>{format(summary.median)}</td>
      <td>{format(summary.minimum)}</td>
      <td>{format(summary.maximum)}</td>
      <td>{format(summary.p90)}</td>
      <td>{format(summary.p95)}</td>
    </tr>
  );
}

interface ComparisonCardProps {
  title: string;
  report: Partial<MetricsReportResponse>;
  badgeClass: string;
}

function ComparisonCard({ title, report, badgeClass }: ComparisonCardProps) {
  const reqs = report.requests ?? { total: 0, successful: 0, failed: 0 };
  const lat = report.latencies_ms;
  const ctx = report.context;

  return (
    <div className="comparison-card">
      <div className="card-header">
        <h3>{title}</h3>
        <span className={`badge ${badgeClass}`}>Benchmark (n={reqs.total})</span>
      </div>

      <div className="comparison-stats">
        <div className="comp-row">
          <span>Success Rate:</span>
          <strong>{reqs.successful} / {reqs.total}</strong>
        </div>
        <div className="comp-row">
          <span>Mean Total Latency:</span>
          <strong>{formatMs(lat?.total?.mean ?? null)}</strong>
        </div>
        <div className="comp-row">
          <span>Median Total Latency:</span>
          <strong>{formatMs(lat?.total?.median ?? null)}</strong>
        </div>
        <div className="comp-row">
          <span>Mean Generation Latency:</span>
          <strong>{formatMs(lat?.generation?.mean ?? null)}</strong>
        </div>
        <div className="comp-row">
          <span>Mean Retrieval Latency:</span>
          <strong>{formatMs(lat?.retrieval?.mean ?? null)}</strong>
        </div>
        <div className="comp-row">
          <span>Mean Context Chars:</span>
          <strong>{formatInt(ctx?.context_size_chars?.mean ?? null)} chars</strong>
        </div>
      </div>
    </div>
  );
}