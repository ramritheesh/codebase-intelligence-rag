"""Ingestion pipeline orchestrating repository scanning, syntax parsing, and metadata indexing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Set

from src.indexing.index_manager import FileIndexAction, IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.models import FileRecord, ScanReport
from src.ingestion.parsers.fallback import FallbackChunker
from src.ingestion.parsers.python_ast import PythonASTParser
from src.ingestion.scanner import RepositoryScanner


class IngestionPipeline:
    """End-to-end ingestion orchestrator for software repositories.
    
    Adheres strictly to read-only operation: never executes or modifies repository code.
    """

    def __init__(
        self,
        repo_root: Path | str,
        index_manager: Optional[IndexManager] = None,
        max_file_size_bytes: int = 512_000,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.max_file_size_bytes = max_file_size_bytes
        self.index_manager = index_manager or IndexManager()
        self.scanner = RepositoryScanner(
            repo_root=self.repo_root,
            max_file_size_bytes=self.max_file_size_bytes,
        )
        self.python_parser = PythonASTParser()
        self.fallback_chunker = FallbackChunker()

    def run(self) -> ScanReport:
        """Execute the ingestion pipeline.
        
        Returns:
            ScanReport containing execution counts, chunk statistics, and errors.
        """
        start_time = time.perf_counter()
        report = ScanReport(repository_path=str(self.repo_root))

        # 1. Scan repository files with gitignore, secret, and size filters
        valid_files, metrics, filter_reasons = self.scanner.scan()
        report.total_files_scanned = metrics["scanned"]
        report.files_ignored = metrics["ignored"]
        report.files_secret = metrics["secret"]
        report.files_oversized = metrics["oversized"]

        active_paths: Set[str] = set()

        # 2. Process each valid file
        for scanned in valid_files:
            active_paths.add(scanned.relative_path)
            action = self.index_manager.determine_action(
                file_path=scanned.relative_path,
                current_hash=scanned.file_hash,
            )

            if action == FileIndexAction.SKIP_UNCHANGED:
                report.files_unchanged += 1
                # Retrieve existing chunk count for report tally
                existing_chunks = self.index_manager.get_file_chunks(scanned.relative_path)
                report.total_chunks += len(existing_chunks)
                continue

            # Read file content safely
            try:
                with open(scanned.absolute_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
            except OSError as e:
                report.errors.append({
                    "file_path": scanned.relative_path,
                    "error": f"Failed to read file: {e}",
                })
                continue

            # Parse content based on language
            try:
                if scanned.language == "python":
                    chunks = self.python_parser.parse(
                        content=content,
                        file_path=scanned.relative_path,
                        file_hash=scanned.file_hash,
                    )
                else:
                    chunks = self.fallback_chunker.parse(
                        content=content,
                        file_path=scanned.relative_path,
                        file_hash=scanned.file_hash,
                        language=scanned.language,
                    )
            except Exception as e:
                # Fallback to line-window chunker if any unexpected parser error occurs
                chunks = self.fallback_chunker.parse(
                    content=content,
                    file_path=scanned.relative_path,
                    file_hash=scanned.file_hash,
                    language=scanned.language,
                    reason=f"Parser exception: {e}",
                )

            # Record file and chunk metadata
            file_record = FileRecord(
                file_path=scanned.relative_path,
                file_hash=scanned.file_hash,
                file_size_bytes=scanned.file_size_bytes,
                language=scanned.language,
                chunk_count=len(chunks),
            )
            self.index_manager.update_file_chunks(file_record, chunks)

            report.files_indexed += 1
            report.total_chunks += len(chunks)

        # 3. Cleanup files that were deleted from repository
        deleted = self.index_manager.cleanup_deleted_files(active_paths)
        report.files_deleted = len(deleted)

        report.duration_seconds = round(time.perf_counter() - start_time, 4)
        return report
