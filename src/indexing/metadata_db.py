"""SQLite metadata store for tracked files, code chunks, FTS5 full-text index, and vector embeddings.

Provides lightweight, persistent, ACID storage with zero external database daemons.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.ingestion.models import CodeChunk, FileRecord

logger = logging.getLogger(__name__)


class MetadataDB:
    """Manages SQLite storage for repository files, syntactic chunks, FTS5 index, and dense vectors."""

    def __init__(self, db_path: Path | str = ":memory:"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create database tables, FTS5 virtual table, and indices if they do not exist."""
        with self.conn:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS files (
                    file_path TEXT PRIMARY KEY,
                    file_hash TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    language TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    indexed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    language TEXT NOT NULL,
                    symbol_name TEXT,
                    symbol_type TEXT,
                    parent_symbol TEXT,
                    file_hash TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (file_path) REFERENCES files(file_path) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_file_path ON chunks(file_path);
                CREATE INDEX IF NOT EXISTS idx_chunks_symbol_name ON chunks(symbol_name);
                CREATE INDEX IF NOT EXISTS idx_chunks_language ON chunks(language);

                -- Dense vector storage
                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    chunk_id TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
                );

                -- SQLite FTS5 Full-Text Search Virtual Table
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    file_path,
                    symbol_name,
                    language,
                    content,
                    tokenize='porter unicode61'
                );
            """)

    def upsert_file(self, record: FileRecord) -> None:
        """Insert or replace a file record."""
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO files (file_path, file_hash, file_size_bytes, language, chunk_count, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    file_hash = excluded.file_hash,
                    file_size_bytes = excluded.file_size_bytes,
                    language = excluded.language,
                    chunk_count = excluded.chunk_count,
                    indexed_at = excluded.indexed_at
                """,
                (
                    record.file_path,
                    record.file_hash,
                    record.file_size_bytes,
                    record.language,
                    record.chunk_count,
                    record.indexed_at,
                ),
            )

    def insert_chunks(self, chunks: List[CodeChunk]) -> None:
        """Insert a batch of code chunks and sync with the FTS5 virtual index."""
        if not chunks:
            return
        chunk_rows = [
            (
                c.chunk_id,
                c.file_path,
                c.start_line,
                c.end_line,
                c.content,
                c.language,
                c.symbol_name,
                c.symbol_type,
                c.parent_symbol,
                c.file_hash,
                json.dumps(c.metadata),
            )
            for c in chunks
        ]
        fts_rows = [
            (
                c.chunk_id,
                c.file_path,
                c.symbol_name or "",
                c.language,
                c.content,
            )
            for c in chunks
        ]

        with self.conn:
            # 1. Insert into relational table
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    chunk_id, file_path, start_line, end_line, content,
                    language, symbol_name, symbol_type, parent_symbol,
                    file_hash, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )
            # 2. Insert into FTS5 virtual table
            # Delete existing FTS entries for these chunk IDs first to prevent duplicates
            chunk_ids = [(c.chunk_id,) for c in chunks]
            self.conn.executemany("DELETE FROM chunks_fts WHERE chunk_id = ?", chunk_ids)
            self.conn.executemany(
                """
                INSERT INTO chunks_fts (chunk_id, file_path, symbol_name, language, content)
                VALUES (?, ?, ?, ?, ?)
                """,
                fts_rows,
            )

    def delete_file_chunks(self, file_path: str) -> None:
        """Delete all chunks and FTS5 entries belonging to a specific file."""
        with self.conn:
            self.conn.execute("DELETE FROM chunks_fts WHERE file_path = ?", (file_path,))
            self.conn.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))

    def delete_file(self, file_path: str) -> None:
        """Delete a file record and cascade-delete its chunks, embeddings, and FTS entries."""
        with self.conn:
            self.conn.execute("DELETE FROM chunks_fts WHERE file_path = ?", (file_path,))
            self.conn.execute("DELETE FROM files WHERE file_path = ?", (file_path,))

    def get_file(self, file_path: str) -> Optional[FileRecord]:
        """Fetch record for a specific file path."""
        cursor = self.conn.execute(
            "SELECT file_path, file_hash, file_size_bytes, language, chunk_count, indexed_at FROM files WHERE file_path = ?",
            (file_path,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return FileRecord(
            file_path=row["file_path"],
            file_hash=row["file_hash"],
            file_size_bytes=row["file_size_bytes"],
            language=row["language"],
            chunk_count=row["chunk_count"],
            indexed_at=row["indexed_at"],
        )

    def get_all_files(self) -> List[FileRecord]:
        """Fetch all indexed file records."""
        cursor = self.conn.execute(
            "SELECT file_path, file_hash, file_size_bytes, language, chunk_count, indexed_at FROM files ORDER BY file_path"
        )
        return [
            FileRecord(
                file_path=row["file_path"],
                file_hash=row["file_hash"],
                file_size_bytes=row["file_size_bytes"],
                language=row["language"],
                chunk_count=row["chunk_count"],
                indexed_at=row["indexed_at"],
            )
            for row in cursor.fetchall()
        ]

    def get_chunks_for_file(self, file_path: str) -> List[CodeChunk]:
        """Retrieve all chunks belonging to a specific file."""
        cursor = self.conn.execute(
            """
            SELECT chunk_id, file_path, start_line, end_line, content,
                   language, symbol_name, symbol_type, parent_symbol,
                   file_hash, metadata_json
            FROM chunks WHERE file_path = ? ORDER BY start_line ASC
            """,
            (file_path,),
        )
        return [self._row_to_chunk(row) for row in cursor.fetchall()]

    def get_all_chunks(self) -> List[CodeChunk]:
        """Retrieve all chunks across the entire indexed repository."""
        cursor = self.conn.execute(
            """
            SELECT chunk_id, file_path, start_line, end_line, content,
                   language, symbol_name, symbol_type, parent_symbol,
                   file_hash, metadata_json
            FROM chunks ORDER BY file_path ASC, start_line ASC
            """
        )
        return [self._row_to_chunk(row) for row in cursor.fetchall()]

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> Dict[str, CodeChunk]:
        """Retrieve chunks in bulk by their unique chunk IDs."""
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        cursor = self.conn.execute(
            f"""
            SELECT chunk_id, file_path, start_line, end_line, content,
                   language, symbol_name, symbol_type, parent_symbol,
                   file_hash, metadata_json
            FROM chunks WHERE chunk_id IN ({placeholders})
            """,
            chunk_ids,
        )
        return {row["chunk_id"]: self._row_to_chunk(row) for row in cursor.fetchall()}

    # --- Vector Embeddings Storage ---

    def save_embeddings(self, embeddings_dict: Dict[str, np.ndarray]) -> None:
        """Store dense vector embeddings for chunks as binary float32 BLOBs."""
        if not embeddings_dict:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                chunk_id,
                vec.astype(np.float32).tobytes(),
                int(vec.shape[0]),
                now_iso,
            )
            for chunk_id, vec in embeddings_dict.items()
        ]
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO chunk_embeddings (chunk_id, embedding, dim, created_at)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )

    def get_existing_embedding_ids(self, chunk_ids: List[str]) -> Set[str]:
        """Check which of the given chunk IDs already have stored embeddings."""
        if not chunk_ids:
            return set()
        placeholders = ",".join("?" for _ in chunk_ids)
        cursor = self.conn.execute(
            f"SELECT chunk_id FROM chunk_embeddings WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        )
        return {row[0] for row in cursor.fetchall()}

    def get_all_embeddings(self) -> Tuple[List[str], np.ndarray]:
        """Fetch all stored embeddings and assemble a 2D float32 matrix.
        
        Returns:
            Tuple of:
            - chunk_ids: List of chunk ID strings corresponding to matrix rows.
            - matrix: 2D numpy array of shape (N, dim), or empty (0, 0) array.
        """
        cursor = self.conn.execute("SELECT chunk_id, embedding, dim FROM chunk_embeddings")
        rows = cursor.fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)

        valid_ids: List[str] = []
        vectors: List[np.ndarray] = []

        for row in rows:
            chunk_id = row["chunk_id"]
            blob = row["embedding"]
            dim = row["dim"]
            try:
                vec = np.frombuffer(blob, dtype=np.float32)
                if vec.shape[0] == dim:
                    valid_ids.append(chunk_id)
                    vectors.append(vec)
                else:
                    logger.warning("Corrupted embedding dimension for chunk %s: expected %d, got %d", chunk_id, dim, vec.shape[0])
            except Exception as e:
                logger.warning("Failed to decode embedding BLOB for chunk %s: %s", chunk_id, e)

        if not vectors:
            return [], np.empty((0, 0), dtype=np.float32)

        matrix = np.vstack(vectors)
        return valid_ids, matrix

    # --- FTS5 Full-Text Keyword Search ---

    def search_fts(self, fts_query: str, limit: int = 20) -> List[Tuple[CodeChunk, float]]:
        """Execute FTS5 keyword search using BM25 ranking.
        
        Args:
            fts_query: Sanitized FTS5 MATCH expression.
            limit: Maximum results to return.
            
        Returns:
            List of (CodeChunk, normalized_bm25_score) tuples sorted by relevance.
        """
        if not fts_query.strip():
            return []

        try:
            cursor = self.conn.execute(
                """
                SELECT c.chunk_id, c.file_path, c.start_line, c.end_line, c.content,
                       c.language, c.symbol_name, c.symbol_type, c.parent_symbol,
                       c.file_hash, c.metadata_json, bm25(chunks_fts) AS bm25_score
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts) ASC
                LIMIT ?
                """,
                (fts_query, limit),
            )
            results = []
            for row in cursor.fetchall():
                chunk = self._row_to_chunk(row)
                raw_bm25 = row["bm25_score"]
                # SQLite FTS5 bm25 returns negative numbers where more negative = better match.
                # Convert to positive normalized relevance score: 1.0 / (1.0 + abs(raw_bm25))
                norm_score = round(1.0 / (1.0 + abs(float(raw_bm25))), 4)
                results.append((chunk, norm_score))
            return results
        except sqlite3.OperationalError as e:
            logger.warning("FTS5 query failed for '%s': %s", fts_query, e)
            return []

    def get_file_count(self) -> int:
        """Count total tracked files."""
        cursor = self.conn.execute("SELECT COUNT(*) FROM files")
        return cursor.fetchone()[0]

    def get_chunk_count(self) -> int:
        """Count total stored chunks."""
        cursor = self.conn.execute("SELECT COUNT(*) FROM chunks")
        return cursor.fetchone()[0]

    def clear(self) -> None:
        """Wipe all stored files, chunks, embeddings, and FTS entries."""
        with self.conn:
            self.conn.execute("DELETE FROM chunks_fts")
            self.conn.execute("DELETE FROM chunk_embeddings")
            self.conn.execute("DELETE FROM chunks")
            self.conn.execute("DELETE FROM files")

    def close(self) -> None:
        """Close database connection."""
        self.conn.close()

    def __enter__(self) -> "MetadataDB":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _row_to_chunk(self, row: sqlite3.Row) -> CodeChunk:
        """Helper to convert a sqlite3.Row to a CodeChunk."""
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        return CodeChunk(
            chunk_id=row["chunk_id"],
            file_path=row["file_path"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            content=row["content"],
            language=row["language"],
            symbol_name=row["symbol_name"],
            symbol_type=row["symbol_type"],
            parent_symbol=row["parent_symbol"],
            file_hash=row["file_hash"],
            metadata=meta,
        )
