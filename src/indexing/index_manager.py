"""Index manager coordinating incremental updates, duplicate detection, and deleted-file cleanup."""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import List, Optional, Set

from src.indexing.metadata_db import MetadataDB
from src.ingestion.models import CodeChunk, FileRecord
from src.retrieval.embedder import LocalEmbedder

logger = logging.getLogger(__name__)


class FileIndexAction(str, Enum):
    """Action to take for a scanned file."""
    INDEX_NEW = "INDEX_NEW"
    SKIP_UNCHANGED = "SKIP_UNCHANGED"
    REINDEX_CHANGED = "REINDEX_CHANGED"


class IndexManager:
    """Manages incremental synchronization between repository files, FTS index, and dense vectors."""

    def __init__(
        self,
        db: Optional[MetadataDB] = None,
        db_path: Path | str = ":memory:",
        embedder: Optional[LocalEmbedder] = None,
        auto_embed: bool = True,
    ):
        self.db = db or MetadataDB(db_path=db_path)
        self.embedder = embedder if auto_embed else None
        self.auto_embed = auto_embed

    def determine_action(self, file_path: str, current_hash: str) -> FileIndexAction:
        """Determine whether a file is new, unchanged, or modified.
        
        Args:
            file_path: Relative file path.
            current_hash: Current SHA-256 hash of file content.
            
        Returns:
            FileIndexAction indicating what operation is needed.
        """
        existing = self.db.get_file(file_path)
        if existing is None:
            return FileIndexAction.INDEX_NEW
        if existing.file_hash == current_hash:
            return FileIndexAction.SKIP_UNCHANGED
        return FileIndexAction.REINDEX_CHANGED

    def update_file_chunks(
        self,
        file_record: FileRecord,
        chunks: List[CodeChunk],
        embed: Optional[bool] = None,
    ) -> None:
        """Update chunks for a file, updating FTS5 and generating embeddings for new chunks.
        
        Args:
            file_record: New or updated FileRecord.
            chunks: List of new CodeChunk instances.
            embed: Explicit override for embedding generation.
        """
        # 1. Delete prior chunks and FTS entries if reindexing
        self.db.delete_file_chunks(file_record.file_path)

        # 2. Record file metadata and insert new chunks into relational DB and FTS5
        file_record.chunk_count = len(chunks)
        self.db.upsert_file(file_record)
        self.db.insert_chunks(chunks)

        # 3. Handle dense vector embedding generation incrementally
        should_embed = self.auto_embed if embed is None else embed
        if should_embed and chunks:
            if self.embedder is None:
                self.embedder = LocalEmbedder.get_instance()

            chunk_ids = [c.chunk_id for c in chunks]
            existing_emb_ids = self.db.get_existing_embedding_ids(chunk_ids)
            chunks_to_embed = [c for c in chunks if c.chunk_id not in existing_emb_ids]

            if chunks_to_embed:
                embeddings_dict = self.embedder.encode_chunks(chunks_to_embed)
                self.db.save_embeddings(embeddings_dict)

    def cleanup_deleted_files(self, active_relative_paths: Set[str]) -> List[str]:
        """Detect and remove files that were previously indexed but no longer exist in the repository.
        
        Cascades deletion to chunks, embeddings, and FTS5 entries.
        
        Args:
            active_relative_paths: Set of currently valid relative file paths found during scanning.
            
        Returns:
            List of deleted file paths removed from storage.
        """
        stored_files = self.db.get_all_files()
        deleted_paths: List[str] = []

        for stored in stored_files:
            if stored.file_path not in active_relative_paths:
                self.db.delete_file(stored.file_path)
                deleted_paths.append(stored.file_path)

        return deleted_paths

    def get_all_chunks(self) -> List[CodeChunk]:
        """Retrieve all indexed chunks across all files (for BM25 / Vector search)."""
        return self.db.get_all_chunks()

    def get_file_chunks(self, file_path: str) -> List[CodeChunk]:
        """Retrieve all chunks for a specific file."""
        return self.db.get_chunks_for_file(file_path)

    def get_tracked_files(self) -> List[FileRecord]:
        """Get all currently tracked file records."""
        return self.db.get_all_files()
