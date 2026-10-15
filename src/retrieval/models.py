"""Retrieval schemas and data models."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from src.ingestion.models import CodeChunk


class RetrievalMethod(str, Enum):
    """Identifier for retrieval strategy."""
    KEYWORD = "keyword"
    VECTOR = "vector"
    HYBRID = "hybrid"


class SearchResult(BaseModel):
    """Normalized search result containing chunk data, relevance score, and source provenance."""
    chunk_id: str = Field(..., description="Unique deterministic chunk ID")
    file_path: str = Field(..., description="Repository-relative file path")
    start_line: int = Field(..., ge=1, description="1-indexed starting line")
    end_line: int = Field(..., ge=1, description="1-indexed ending line")
    content: str = Field(..., description="Exact raw text content of the chunk")
    language: str = Field(..., description="Programming language")
    symbol_name: Optional[str] = Field(None, description="Symbol name if available")
    symbol_type: Optional[str] = Field(None, description="Symbol type (function, method, class, etc.)")
    parent_symbol: Optional[str] = Field(None, description="Parent class or namespace")
    score: float = Field(..., description="Relevance or fusion score")
    rank: int = Field(default=1, ge=1, description="1-indexed position in ranked output")
    retrieval_method: RetrievalMethod = Field(..., description="Retrieval strategy that produced this result")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional context or component ranks")

    @classmethod
    def from_chunk(
        cls,
        chunk: CodeChunk,
        score: float,
        method: RetrievalMethod,
        rank: int = 1,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> SearchResult:
        """Construct a SearchResult from an underlying CodeChunk."""
        combined_meta = dict(chunk.metadata)
        if extra_metadata:
            combined_meta.update(extra_metadata)

        return cls(
            chunk_id=chunk.chunk_id,
            file_path=chunk.file_path,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            content=chunk.content,
            language=chunk.language,
            symbol_name=chunk.symbol_name,
            symbol_type=chunk.symbol_type,
            parent_symbol=chunk.parent_symbol,
            score=round(score, 6),
            rank=rank,
            retrieval_method=method,
            metadata=combined_meta,
        )
