"""Pydantic request and response schemas for the Codebase Intelligence RAG API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """System health status and dependent component availability."""
    status: str = Field(..., example="ok")
    version: str = Field("0.1.0", description="API version")
    ollama: Dict[str, Any] = Field(..., description="Local Ollama service status")
    database: Dict[str, Any] = Field(..., description="SQLite database and FTS5 status")
    embedder: Dict[str, Any] = Field(..., description="Local embedding model details")


class StatusResponse(BaseModel):
    """Index statistics and repository tracking status."""
    indexed: bool = Field(..., description="Whether a repository is currently indexed")
    repository_path: Optional[str] = Field(None, description="Current indexed repository path")
    total_files: int = Field(0, description="Total source files indexed")
    total_chunks: int = Field(0, description="Total code chunks indexed")
    languages: Dict[str, int] = Field(default_factory=dict, description="File counts by language")
    embedding_dim: int = Field(384, description="Vector embedding dimension")
    fts_enabled: bool = Field(True, description="Whether FTS5 full-text indexing is active")


class IndexRequest(BaseModel):
    """Request payload for indexing a local repository."""
    repo_path: str = Field(..., min_length=1, description="Absolute or relative path to a local directory")


class IndexResponse(BaseModel):
    """Response returned upon completion of repository ingestion and indexing."""
    status: str = Field(..., example="indexed")
    repository_path: str = Field(..., description="Resolved local repository path")
    total_files: int = Field(..., description="Total files processed")
    total_chunks: int = Field(..., description="Total syntactic chunks stored")
    duration_seconds: float = Field(..., description="Execution time in seconds")
    files_indexed: int = Field(0, description="New or modified files indexed")
    files_unchanged: int = Field(0, description="Unmodified files skipped")
    files_deleted: int = Field(0, description="Stale files cleaned up")
    errors: List[Dict[str, Any]] = Field(default_factory=list, description="Non-fatal scan or parsing errors")


class SearchRequest(BaseModel):
    """Request payload for codebase search."""
    query: str = Field(..., min_length=1, description="Search query string or code identifier")
    mode: Literal["keyword", "vector", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval strategy: 'keyword' (FTS5 BM25), 'vector' (MiniLM dense), or 'hybrid' (RRF fusion)"
    )
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum number of candidate chunks to return")


class SearchResultItem(BaseModel):
    """Individual code chunk search hit."""
    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    symbol_name: Optional[str] = None
    symbol_type: Optional[str] = None
    score: float
    content: str
    method: str


class SearchResponse(BaseModel):
    """Search response containing ranked code chunks and execution metadata."""
    query: str
    mode: str
    total_results: int
    results: List[SearchResultItem]
    duration_ms: float


class AskRequest(BaseModel):
    """Request payload for grounded natural language question answering."""
    question: str = Field(..., min_length=1, description="Natural language question about the repository")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of supporting code chunks to retrieve")


class CitationItem(BaseModel):
    """Verified citation with source coordinates and claim support."""
    file_path: str
    start_line: int
    end_line: int
    symbol_name: Optional[str] = None
    chunk_id: str
    excerpt: Optional[str] = None
    supports_claim: bool = True
    claim_sentence: Optional[str] = None
    verification_note: str = "Line range and file verified against indexed chunk"


class AskResponse(BaseModel):
    """Answer response grounded in retrieved code with citation validation."""
    question: str
    answer: str
    status: str = Field(..., description="One of: answered, abstained, partial_evidence, service_unavailable")
    abstention_reason: Optional[str] = None
    citations: List[CitationItem] = Field(default_factory=list)
    citations_verified: bool = Field(
        ...,
        description="True if all citations were validated against indexed chunk boundaries and supported claims"
    )
    factually_verified: bool = Field(
        default=False,
        description="Always False by default. Distinguishes syntactic/claim citation verification from factual truth."
    )
    unverified_citations_removed: int = 0
    retrieved_evidence: List[SearchResultItem] = Field(default_factory=list)
    model_name: str
    latency_seconds: float
    is_partial_evidence: bool = False
    contradiction_detected: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
