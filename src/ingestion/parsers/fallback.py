"""Line-window and indentation-aware fallback chunker for unsupported files or syntax errors."""

from __future__ import annotations

from typing import List, Optional

from src.ingestion.models import CodeChunk
from src.ingestion.parsers.base import BaseParser
from src.ingestion.secret_detector import sanitize_content


class FallbackChunker(BaseParser):
    """Reliable line-window chunker that guarantees exact line boundaries.
    
    Used for non-Python files (Markdown, JSON, YAML, etc.) and as a graceful
    fallback whenever a file contains syntax errors.
    """

    def __init__(
        self,
        chunk_size_lines: int = 50,
        overlap_lines: int = 10,
        min_chunk_lines: int = 3,
    ):
        self.chunk_size_lines = chunk_size_lines
        self.overlap_lines = overlap_lines
        self.min_chunk_lines = min_chunk_lines

    def parse(
        self,
        content: str,
        file_path: str,
        file_hash: str,
        language: str = "text",
        symbol_prefix: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> List[CodeChunk]:
        """Split content into overlapping line-bounded chunks."""
        # Sanitize any high-confidence sensitive tokens in place
        clean_content = sanitize_content(content)
        lines = clean_content.splitlines()
        total_lines = len(lines)

        if total_lines == 0:
            return []

        chunks: List[CodeChunk] = []

        # If file is smaller than chunk size, return it as a single chunk
        if total_lines <= self.chunk_size_lines:
            chunk_content = "\n".join(lines)
            meta = {}
            if reason:
                meta["fallback_reason"] = reason

            chunks.append(
                CodeChunk.create(
                    file_path=file_path,
                    start_line=1,
                    end_line=total_lines,
                    content=chunk_content,
                    language=language,
                    file_hash=file_hash,
                    symbol_name=f"{symbol_prefix or 'block'}_1_{total_lines}",
                    symbol_type="block",
                    metadata=meta,
                )
            )
            return chunks

        # Sliding window with overlap
        step = max(1, self.chunk_size_lines - self.overlap_lines)
        start_idx = 0
        chunk_index = 1

        while start_idx < total_lines:
            end_idx = min(start_idx + self.chunk_size_lines, total_lines)
            
            # Avoid tiny trailing chunks if possible
            if (total_lines - end_idx) < self.min_chunk_lines and end_idx < total_lines:
                end_idx = total_lines

            chunk_lines = lines[start_idx:end_idx]
            chunk_content = "\n".join(chunk_lines)

            meta = {}
            if reason:
                meta["fallback_reason"] = reason

            chunks.append(
                CodeChunk.create(
                    file_path=file_path,
                    start_line=start_idx + 1,  # 1-indexed
                    end_line=end_idx,          # 1-indexed
                    content=chunk_content,
                    language=language,
                    file_hash=file_hash,
                    symbol_name=f"{symbol_prefix or 'block'}_{chunk_index}",
                    symbol_type="block",
                    metadata=meta,
                )
            )

            if end_idx == total_lines:
                break

            start_idx += step
            chunk_index += 1

        return chunks
