// Module: client
// Path: frontend/src/api/client.ts
// Purpose: Typed HTTP client for communicating exclusively with FastAPI.
// Description: Encapsulates VITE_API_BASE_URL configuration, request/response
// TypeScript contracts, and structured API error parsing.

export const API_BASE_URL: string = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export interface QueryRequest {
  question: string;
  request_id?: string | null;
}

export interface CacheSummary {
  hit: boolean;
  lookup_latency_ms: number;
  status: string;
}

export interface RetrievalSummary {
  latency_ms: number;
  k_configured: number;
  documents_retrieved: number;
  status: string;
}

export interface TokenSummary {
  prompt_tokens: number | null;
  generation_tokens: number | null;
  total_tokens: number | null;
}

export interface QueryResponse {
  answer: string;
  request_id: string;
  total_latency_ms: number;
  generation_latency_ms: number;
  ttft_ms: number | null;
  sources: string[];
  cache: CacheSummary;
  retrieval: RetrievalSummary;
  tokens: TokenSummary;
}

export interface HealthResponse {
  status: string;
  chroma_connected: boolean;
  chroma_documents: number;
  ollama_reachable: boolean;
}

export interface MetricSummary {
  count: number;
  mean: number | null;
  median: number | null;
  minimum: number | null;
  maximum: number | null;
  std_dev: number | null;
  p90: number | null;
  p95: number | null;
}

export interface MetricsReportResponse {
  requests: {
    total: number;
    successful: number;
    failed: number;
  };
  latencies_ms: {
    total: MetricSummary;
    retrieval: MetricSummary;
    context: MetricSummary;
    prompt: MetricSummary;
    generation: MetricSummary;
    ttft: MetricSummary;
  };
  tokens: {
    prompt_tokens: MetricSummary;
    generation_tokens: MetricSummary;
    total_tokens: MetricSummary;
  };
  context: {
    context_size_chars: MetricSummary;
  };
}

export interface ExperimentBenchmarksResponse {
  baseline: Partial<MetricsReportResponse>;
  optimized: Partial<MetricsReportResponse>;
}

export class ApiError extends Error {
  public readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as {
      detail?: string | Array<{ msg?: string }>;
    };
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (Array.isArray(body.detail) && body.detail.length > 0) {
      return body.detail.map((d) => d.msg ?? "Validation error").join("; ");
    }
  } catch {
    // Fallback to HTTP status text if body is not valid JSON
  }
  return `HTTP ${response.status}: ${response.statusText || "Request failed"}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    const message = await parseErrorMessage(response);
    throw new ApiError(response.status, message);
  }

  return (await response.json()) as T;
}

export function checkHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/v1/health");
}

export function submitQuery(payload: QueryRequest): Promise<QueryResponse> {
  return requestJson<QueryResponse>("/api/v1/query", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchMetrics(): Promise<MetricsReportResponse> {
  return requestJson<MetricsReportResponse>("/api/v1/metrics");
}

export function fetchExperiments(): Promise<ExperimentBenchmarksResponse> {
  return requestJson<ExperimentBenchmarksResponse>("/api/v1/metrics/experiments");
}