"""FastAPI application factory and middleware configuration for Codebase Intelligence RAG."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import AppState, router

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    rag_state: Optional[AppState] = None,
    db_path: Optional[str] = None,
) -> FastAPI:
    """Build and configure the FastAPI application.
    
    Args:
        rag_state: Optional preconfigured AppState (used for testing or custom mocks).
        db_path: Optional SQLite database file path.
        
    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="Codebase Intelligence RAG",
        description="Local-first codebase search, syntax parsing, and grounded Q&A with verified citations.",
        version="0.1.0",
    )

    # 1. State setup
    if rag_state is not None:
        app.state.rag_state = rag_state
    else:
        actual_db_path = db_path or "data/metadata.db"
        app.state.rag_state = AppState(db_path=actual_db_path)

    # 2. CORS configuration restricted to local loopback
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # 3. Mount API routers (both root and /api prefixed)
    app.include_router(router)
    app.include_router(router, prefix="/api")

    # 4. Serve embedded Single-Page Application (SPA)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_index():
            index_path = STATIC_DIR / "index.html"
            if index_path.exists():
                return FileResponse(index_path)
            return {"message": "Codebase Intelligence RAG API is running. UI index.html not found."}

    return app


# Default ASGI application instance for 'uvicorn src.api.app:app'
app = create_app()
