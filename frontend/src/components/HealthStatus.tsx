// Module: HealthStatus
// Path: frontend/src/components/HealthStatus.tsx
// Purpose: Compact backend readiness badge consuming GET /api/v1/health.
// Description: Displays FastAPI, ChromaDB record count, and Ollama status
// with manual refresh and loading/offline state handling.

import { useEffect, useState } from "react";

import { ApiError, checkHealth } from "../api/client";
import type { HealthResponse } from "../api/client";

export function HealthStatus() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [isChecking, setIsChecking] = useState(true);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    let cancelled = false;

    async function fetchStatus() {
      setIsChecking(true);
      try {
        const data = await checkHealth();
        if (!cancelled) {
          setHealth(data);
          setErrorText(null);
        }
      } catch (err) {
        if (!cancelled) {
          setHealth(null);
          if (err instanceof ApiError) {
            setErrorText(`Error ${err.status}: ${err.message}`);
          } else {
            setErrorText("Backend Offline");
          }
        }
      } finally {
        if (!cancelled) {
          setIsChecking(false);
        }
      }
    }

    void fetchStatus();
    return () => {
      cancelled = true;
    };
  }, [refreshTick]);

  let pillClass = "health-pill status-neutral";
  let statusText = "Checking backend...";

  if (!isChecking) {
    if (health && health.status === "healthy") {
      pillClass = "health-pill status-healthy";
      statusText = `Healthy | ${health.chroma_documents} chunks | Ollama Online`;
    } else if (health) {
      pillClass = "health-pill status-degraded";
      const ollamaLabel = health.ollama_reachable
        ? "Ollama Online"
        : "Ollama Offline";
      statusText = `Degraded | ${health.chroma_documents} chunks | ${ollamaLabel}`;
    } else {
      pillClass = "health-pill status-offline";
      statusText = errorText ?? "Backend Offline";
    }
  }

  return (
    <div className="health-bar">
      <span className={pillClass} title={statusText}>
        {statusText}
      </span>
      <button
        type="button"
        className="refresh-btn"
        disabled={isChecking}
        onClick={() => setRefreshTick((tick) => tick + 1)}
      >
        Refresh
      </button>
    </div>
  );
}