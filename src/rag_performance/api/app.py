# pyright: reportMissingImports=false, reportUntypedFunctionDecorator=false
# pyright: reportUnknownParameterType=false
# mypy: disable-error-code="untyped-decorator"
# Module: app_factory
# Path: src/rag_performance/api/app.py
# Purpose: FastAPI application factory for the RAG performance system.
# Description: Configures CORS, registers global exception handlers
# for HTTP status codes, and mounts API resource routers.

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from rag_performance.api.routers import health, ingest, metrics, query
from rag_performance.logging import get_logger

logger = get_logger(__name__)


def create_app() -> Any:
    """Create and configure the FastAPI application instance."""
    app: Any = FastAPI(
        title="RAG Performance Optimization System API",
        version="1.0.0",
        description=(
            "Clean API boundary exposing modular RAG question answering, "
            "health monitoring, telemetry reporting, and knowledge ingestion."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ValueError)
    def value_error_handler(
        request: Request,
        exc: ValueError,
    ) -> JSONResponse:
        """Translate domain ValueError into HTTP 400 Bad Request."""
        logger.warning("API validation error: %s (path=%s)", exc, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    @app.exception_handler(TypeError)
    def type_error_handler(
        request: Request,
        exc: TypeError,
    ) -> JSONResponse:
        """Translate domain TypeError into HTTP 502 Bad Gateway."""
        logger.error("API type error: %s (path=%s)", exc, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"detail": str(exc)},
        )

    @app.exception_handler(Exception)
    def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        """Capture unhandled exceptions and return HTTP 500 safely."""
        logger.error(
            "Unhandled server error: %s (path=%s)",
            type(exc).__name__,
            request.url.path,
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )

    api_prefix = "/api/v1"
    app.include_router(query.router, prefix=api_prefix)
    app.include_router(health.router, prefix=api_prefix)
    app.include_router(metrics.router, prefix=api_prefix)
    app.include_router(ingest.router, prefix=api_prefix)

    @app.get("/", tags=["Root"])
    def root() -> dict[str, str]:
        """Root status probe."""
        return {
            "system": "RAG Performance Optimization System",
            "status": "online",
            "docs_url": "/docs",
        }

    return app


app: Any = create_app()


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the API server via Uvicorn."""
    import uvicorn

    uvicorn.run("rag_performance.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run_server()
