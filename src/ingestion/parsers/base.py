"""Base interface for syntax-aware code parsers and chunkers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from src.ingestion.models import CodeChunk


class BaseParser(ABC):
    """Abstract base class for all code chunking and parsing strategies."""

    @abstractmethod
    def parse(self, content: str, file_path: str, file_hash: str) -> List[CodeChunk]:
        """Parse source file content into discrete, syntax-aware or windowed CodeChunks.
        
        Args:
            content: Raw UTF-8 source string of the file.
            file_path: Relative path of the file from repository root.
            file_hash: SHA-256 hash of the complete file content.
            
        Returns:
            List of deterministic CodeChunk objects preserving exact line numbers.
        """
        pass
