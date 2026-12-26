// Module: App
// Path: frontend/src/App.tsx
// Purpose: Top-level application shell for the RAG UI.
// Description: Renders header with HealthStatus badge and tab navigation
// between the QueryPanel and PerformanceDashboard.

import { useState } from "react";
import { HealthStatus } from "./components/HealthStatus";
import { QueryPanel } from "./components/QueryPanel";
import { PerformanceDashboard } from "./components/PerformanceDashboard";

export function App() {
  const [activeTab, setActiveTab] = useState<"ask" | "dashboard">("ask");

  return (
    <div className="app-container">
      <header className="app-header">
        <div>
          <h1>RAG Performance Optimization System</h1>
          <p className="subtitle">
            Modular Local RAG Interface &amp; Observability Dashboard
          </p>
        </div>
        <HealthStatus />
      </header>

      <nav className="main-nav">
        <button
          type="button"
          className={`nav-tab ${activeTab === "ask" ? "active" : ""}`}
          onClick={() => setActiveTab("ask")}
        >
          Ask RAG
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === "dashboard" ? "active" : ""}`}
          onClick={() => setActiveTab("dashboard")}
        >
          Performance Dashboard
        </button>
      </nav>

      <main>
        {activeTab === "ask" && <QueryPanel />}
        {activeTab === "dashboard" && <PerformanceDashboard />}
      </main>
    </div>
  );
}

export default App;