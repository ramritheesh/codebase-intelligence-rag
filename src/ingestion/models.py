"""Data models and schemas for codebase ingestion and chunking."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CodeChunk(BaseModel):
    """Represents a discrete syntactic or logical chunk of source code.
    
    Designed for unified reuse across BM25 lexical indexing, dense vector
    embedding, and grounded citation verification.
    """
    chunk_id: str = Field(..., description="Deterministic unique ID based on content, path, and line bounds")
    file_path: str = Field(..., description="Repository-relative file path (forward-slash normalized)")
    start_line: int = Field(..., ge=1, description="1-indexed starting line number in the source file")
    end_line: int = Field(..., ge=1, description="1-indexed ending line number in the source file")
    content: str = Field(..., description="Exact raw text content of the chunk")
    language: str = Field(..., description="Programming language or format (e.g. python, markdown)")
    symbol_name: Optional[str] = Field(None, description="Identifier of the symbol (e.g. MyClass.process_data)")
    symbol_type: Optional[str] = Field(None, description="Type of symbol: function, method, class, module_doc, block")
    parent_symbol: Optional[str] = Field(None, description="Enclosing class or parent scope if applicable")
    file_hash: str = Field(..., description="SHA-256 hash of the entire parent source file")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional context (e.g. params, decorators)")

    @classmethod
    def create(
        cls,
        file_path: str,
        start_line: int,
        end_line: int,
        content: str,
        language: str,
        file_hash: str,
        symbol_name: Optional[str] = None,
        symbol_type: Optional[str] = None,
        parent_symbol: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CodeChunk:
        """Construct a CodeChunk with a deterministic, reproducible chunk_id."""
        normalized_path = file_path.replace("\\", "/").strip("/")
        meta = metadata or {}
        
        # Deterministic ID combining path, line boundaries, symbol, and content hash
        content_hash = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()[:12]
        symbol_key = symbol_name or "block"
        id_source = f"{normalized_path}:{start_line}:{end_line}:{symbol_key}:{content_hash}"
        chunk_id = hashlib.sha256(id_source.encode("utf-8")).hexdigest()[:16]

        return cls(
            chunk_id=chunk_id,
            file_path=normalized_path,
            start_line=start_line,
            end_line=end_line,
            content=content,
            language=language,
            symbol_name=symbol_name,
            symbol_type=symbol_type,
            parent_symbol=parent_symbol,
            file_hash=file_hash,
            metadata=meta,
        )


class FileRecord(BaseModel):
    """Metadata record for an indexed file."""
    file_path: str = Field(..., description="Relative file path")
    file_hash: str = Field(..., description="SHA-256 checksum of file contents")
    file_size_bytes: int = Field(..., ge=0, description="Size in bytes")
    language: str = Field(..., description="Detected programming language")
    chunk_count: int = Field(default=0, ge=0, description="Number of chunks extracted from this file")
    indexed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of indexing"
    )


class ScanReport(BaseModel):
    """Summary of repository scanning and ingestion execution."""
    repository_path: str
    total_files_scanned: int = 0
    files_indexed: int = 0
    files_unchanged: int = 0
    files_ignored: int = 0
    files_secret: int = 0
    files_oversized: int = 0
    files_deleted: int = 0
    total_chunks: int = 0
    duration_seconds: float = 0.0
    errors: List[Dict[str, str]] = Field(default_factory=list)
