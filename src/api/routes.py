"""API route endpoints and state management for Codebase Intelligence RAG."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status

from src.api.schemas import (
    AskRequest,
    AskResponse,
    CitationItem,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    StatusResponse,
)
from src.generation.answer_engine import AnswerEngine
from src.generation.ollama_client import OllamaClient
from src.indexing.index_manager import IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.models import SearchResult

logger = logging.getLogger(__name__)

# Sensitive root/system directories forbidden from indexing
BLOCKED_PATH_PREFIXES = (
    "/etc",
    "/private/etc",
    "/System",
    "/Library",
    "/bin",
    "/sbin",
    "/usr/bin",
    "/usr/sbin",
    "/dev",
    "/proc",
    "/sys",
)


class AppState:
    """Encapsulates shared backend state, storage connections, and AI engines."""

    def __init__(
        self,
        db_path: Path | str = "data/metadata.db",
        embedder: Optional[LocalEmbedder] = None,
        ollama_client: Optional[OllamaClient] = None,
        answer_engine: Optional[AnswerEngine] = None,
    ):
        self.db_path = str(db_path)
        self.db = MetadataDB(db_path=self.db_path)
        self.embedder = embedder or LocalEmbedder.get_instance()
        self.index_manager = IndexManager(db=self.db, embedder=self.embedder, auto_embed=True)
        self.retriever = HybridRetriever(db=self.db, embedder=self.embedder)
        self.ollama_client = ollama_client or OllamaClient()
        self.answer_engine = answer_engine or AnswerEngine(
            retriever=self.retriever,
            ollama_client=self.ollama_client,
        )
        self.indexed_repo_path: Optional[str] = None
        self.indexing_lock = asyncio.Lock()


def get_app_state(request: Request) -> AppState:
    """Dependency provider for retrieving application state."""
    return request.app.state.rag_state


def validate_repository_path(repo_path: str) -> Path:
    """Validate that the target repository path is safe, local, and accessible.
    
    Prevents path traversal attacks and indexing of sensitive OS directories.
    """
    clean_path = repo_path.strip()
    if not clean_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Repository path cannot be empty.",
        )

    resolved = Path(clean_path).expanduser().resolve()

    # Disallow root
    if str(resolved) == "/" or resolved.parent == resolved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Indexing filesystem root '/' is strictly prohibited for security.",
        )

    # Disallow sensitive OS prefixes
    str_resolved = str(resolved)
    for prefix in BLOCKED_PATH_PREFIXES:
        if str_resolved == prefix or str_resolved.startswith(prefix + "/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Access to sensitive system path '{prefix}' is forbidden.",
            )

    if not resolved.exists():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Repository path does not exist: {clean_path}",
        )

    if not resolved.is_dir():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Target path is not a directory: {clean_path}",
        )

    return resolved


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def get_health(state: AppState = Depends(get_app_state)) -> HealthResponse:
    """Check service health and dependency connectivity (Ollama, SQLite, Embedder)."""
    ollama_ok = state.ollama_client.is_available()
    db_ok = True
    try:
        file_count = state.db.get_file_count()
        chunk_count = state.db.get_chunk_count()
    except Exception as e:
        logger.error("Database health check failed: %s", e)
        db_ok = False
        file_count, chunk_count = 0, 0

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version="0.1.0",
        ollama={
            "available": ollama_ok,
            "model": getattr(state.ollama_client, "model", "qwen2.5:0.5b"),
            "host": getattr(state.ollama_client, "base_url", getattr(state.ollama_client, "host", "http://127.0.0.1:11434")),
        },
        database={
            "connected": db_ok,
            "fts5_available": True,
            "file_count": file_count,
            "chunk_count": chunk_count,
        },
        embedder={
            "model": getattr(state.embedder, "model_name", "all-MiniLM-L6-v2"),
            "dimension": getattr(state.embedder, "embedding_dim", 384),
            "device": str(getattr(getattr(state.embedder, "model", None), "device", "cpu")),
        },
    )


@router.get("/status", response_model=StatusResponse)
def get_status(state: AppState = Depends(get_app_state)) -> StatusResponse:
    """Return index tracking status, file/chunk tallies, and language breakdown."""
    total_files = state.db.get_file_count()
    total_chunks = state.db.get_chunk_count()

    # Query language breakdown
    cursor = state.db.conn.execute("SELECT language, COUNT(*) FROM files GROUP BY language")
    languages = {row[0]: row[1] for row in cursor.fetchall()}

    return StatusResponse(
        indexed=(total_files > 0),
        repository_path=state.indexed_repo_path,
        total_files=total_files,
        total_chunks=total_chunks,
        languages=languages,
        embedding_dim=getattr(state.embedder, "embedding_dim", 384),
        fts_enabled=True,
    )


@router.post("/index", response_model=IndexResponse)
async def index_repository(
    request: IndexRequest,
    state: AppState = Depends(get_app_state),
) -> IndexResponse:
    """Index a local repository asynchronously without blocking the event loop."""
    if state.indexing_lock.locked():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An indexing operation is already in progress.",
        )

    resolved_path = validate_repository_path(request.repo_path)

    async with state.indexing_lock:
        def _run_ingestion():
            pipeline = IngestionPipeline(
                repo_root=resolved_path,
                index_manager=state.index_manager,
            )
            return pipeline.run()

        report = await asyncio.to_thread(_run_ingestion)
        state.indexed_repo_path = str(resolved_path)

    return IndexResponse(
        status="indexed",
        repository_path=str(resolved_path),
        total_files=report.total_files_scanned,
        total_chunks=report.total_chunks,
        duration_seconds=report.duration_seconds,
        files_indexed=report.files_indexed,
        files_unchanged=report.files_unchanged,
        files_deleted=report.files_deleted,
        errors=report.errors,
    )


@router.post("/search", response_model=SearchResponse)
def search_codebase(
    request: SearchRequest,
    state: AppState = Depends(get_app_state),
) -> SearchResponse:
    """Search codebase using keyword (BM25), dense vector, or hybrid RRF fusion."""
    clean_query = request.query.strip()
    if not clean_query:
        return SearchResponse(
            query=request.query,
            mode=request.mode,
            total_results=0,
            results=[],
            duration_ms=0.0,
        )

    start_time = time.perf_counter()
    if request.mode == "keyword":
        raw_results = state.retriever.search_keyword(clean_query, top_k=request.top_k)
    elif request.mode == "vector":
        raw_results = state.retriever.search_vector(clean_query, top_k=request.top_k)
    else:
        raw_results = state.retriever.search(clean_query, top_k=request.top_k)

    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

    items = [
        SearchResultItem(
            chunk_id=r.chunk_id,
            file_path=r.file_path,
            start_line=r.start_line,
            end_line=r.end_line,
            language=r.language,
            symbol_name=r.symbol_name,
            symbol_type=r.symbol_type,
            score=round(r.score, 4),
            content=r.content,
            method=r.retrieval_method.value,
        )
        for r in raw_results
    ]

    return SearchResponse(
        query=clean_query,
        mode=request.mode,
        total_results=len(items),
        results=items,
        duration_ms=duration_ms,
    )


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    state: AppState = Depends(get_app_state),
) -> AskResponse:
    """Answer code-related questions grounded in retrieved evidence with verified citations."""
    clean_question = request.question.strip()
    if not clean_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question string cannot be empty.",
        )

    # Execute answering pipeline in a worker thread to prevent blocking Ollama calls
    grounded_answer = await asyncio.to_thread(
        state.answer_engine.answer_question,
        clean_question,
        request.top_k,
    )

    citations = [
        CitationItem(
            file_path=c.file_path,
            start_line=c.start_line,
            end_line=c.end_line,
            symbol_name=c.symbol_name,
            chunk_id=c.chunk_id,
            excerpt=c.excerpt,
            supports_claim=c.supports_claim,
            claim_sentence=c.claim_sentence,
            verification_note=c.verification_note,
        )
        for c in grounded_answer.citations
    ]

    evidence_items = [
        SearchResultItem(
            chunk_id=r.chunk_id,
            file_path=r.file_path,
            start_line=r.start_line,
            end_line=r.end_line,
            language=r.language,
            symbol_name=r.symbol_name,
            symbol_type=r.symbol_type,
            score=round(r.score, 4),
            content=r.content,
            method=r.retrieval_method.value,
        )
        for r in grounded_answer.retrieved_evidence
    ]

    return AskResponse(
        question=grounded_answer.query,
        answer=grounded_answer.answer,
        status=grounded_answer.status.value,
        abstention_reason=grounded_answer.abstention_reason,
        citations=citations,
        citations_verified=grounded_answer.citations_verified,
        factually_verified=False,  # Explicit architectural guarantee
        unverified_citations_removed=grounded_answer.unverified_citations_removed,
        retrieved_evidence=evidence_items,
        model_name=grounded_answer.model_name,
        latency_seconds=grounded_answer.latency_seconds,
        is_partial_evidence=grounded_answer.is_partial_evidence,
        contradiction_detected=grounded_answer.contradiction_detected,
        metadata=grounded_answer.metadata,
    )
