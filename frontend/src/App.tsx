// Module: App
// Path: frontend/src/App.tsx
// Purpose: Top-level application shell for the RAG UI.
// Description: Renders header with HealthStatus indicator and main panels.

import { HealthStatus } from "./components/HealthStatus";
import { QueryPanel } from "./components/QueryPanel";

export function App() {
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

      <main>
        <QueryPanel />
      </main>
    </div>
  );
}

export default App;