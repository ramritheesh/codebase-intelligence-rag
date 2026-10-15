"""Integration tests for end-to-end repository ingestion, incremental updates, and cleanup."""

import tempfile
import unittest
from pathlib import Path

from src.indexing.index_manager import IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.pipeline import IngestionPipeline


class TestPipelineIntegration(unittest.TestCase):
    """Verify end-to-end pipeline execution, duplicate detection, and incremental updates."""

    def setUp(self):
        self.temp_repo = tempfile.TemporaryDirectory()
        self.repo_path = Path(self.temp_repo.name)

        self.temp_db = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_db.name) / "test_index.db"
        self.active_dbs = []

        # Populate a sample repository structure
        (self.repo_path / "README.md").write_text("# Sample Project\nDocumentation content here.", encoding="utf-8")
        
        src_dir = self.repo_path / "src"
        src_dir.mkdir()
        (src_dir / "math_ops.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a + b\n\ndef sub(a: int, b: int) -> int:\n    return a - b\n",
            encoding="utf-8",
        )
        (src_dir / "data.json").write_text('{"name": "test", "version": 1}', encoding="utf-8")

        # Excluded items
        (self.repo_path / ".env").write_text("API_KEY=secret_val", encoding="utf-8")
        venv_dir = self.repo_path / ".venv"
        venv_dir.mkdir()
        (venv_dir / "lib.py").write_text("print('venv')", encoding="utf-8")

    def tearDown(self):
        for db in self.active_dbs:
            try:
                db.close()
            except Exception:
                pass
        self.temp_repo.cleanup()
        self.temp_db.cleanup()

    def _create_db(self) -> MetadataDB:
        db = MetadataDB(db_path=self.db_path)
        self.active_dbs.append(db)
        return db

    def test_initial_ingestion(self):
        """Initial ingestion should process valid files and skip secrets and venvs."""
        db = self._create_db()
        mgr = IndexManager(db=db)
        pipeline = IngestionPipeline(repo_root=self.repo_path, index_manager=mgr)

        report = pipeline.run()

        self.assertEqual(report.files_indexed, 3)  # README.md, src/math_ops.py, src/data.json
        self.assertEqual(report.files_secret, 1)   # .env
        self.assertGreater(report.total_chunks, 0)
        self.assertEqual(report.files_deleted, 0)

        # Check DB records
        all_chunks = mgr.get_all_chunks()
        paths = {c.file_path for c in all_chunks}
        self.assertIn("README.md", paths)
        self.assertIn("src/math_ops.py", paths)
        self.assertIn("src/data.json", paths)
        self.assertNotIn(".env", paths)
        self.assertNotIn(".venv/lib.py", paths)

    def test_duplicate_indexing_skips_unchanged_files(self):
        """Re-indexing unchanged repository must detect duplicate hashes and skip all files."""
        db = self._create_db()
        mgr = IndexManager(db=db)
        pipeline = IngestionPipeline(repo_root=self.repo_path, index_manager=mgr)

        report1 = pipeline.run()
        self.assertEqual(report1.files_indexed, 3)
        self.assertEqual(report1.files_unchanged, 0)

        # Run again without changing any file
        report2 = pipeline.run()
        self.assertEqual(report2.files_indexed, 0)
        self.assertEqual(report2.files_unchanged, 3)
        self.assertEqual(report2.total_chunks, report1.total_chunks)

    def test_changed_file_reindexing(self):
        """Modifying one file must re-index only that file and preserve others."""
        db = self._create_db()
        mgr = IndexManager(db=db)
        pipeline = IngestionPipeline(repo_root=self.repo_path, index_manager=mgr)
        pipeline.run()

        # Modify src/math_ops.py
        target = self.repo_path / "src" / "math_ops.py"
        target.write_text(
            "def multiply(a: int, b: int) -> int:\n    return a * b\n",
            encoding="utf-8",
        )

        report_update = pipeline.run()
        self.assertEqual(report_update.files_indexed, 1)    # Only math_ops.py reindexed
        self.assertEqual(report_update.files_unchanged, 2)  # README.md and data.json unchanged

        # Verify old chunks were replaced
        updated_chunks = mgr.get_file_chunks("src/math_ops.py")
        symbols = [c.symbol_name for c in updated_chunks if c.symbol_name]
        self.assertIn("multiply", symbols)
        self.assertNotIn("add", symbols)

    def test_deleted_file_cleanup(self):
        """Deleting a file from the repository must purge its metadata and chunks from the database."""
        db = self._create_db()
        mgr = IndexManager(db=db)
        pipeline = IngestionPipeline(repo_root=self.repo_path, index_manager=mgr)
        pipeline.run()

        # Confirm data.json exists in DB
        self.assertIsNotNone(db.get_file("src/data.json"))
        self.assertGreater(len(mgr.get_file_chunks("src/data.json")), 0)

        # Delete data.json on disk
        (self.repo_path / "src" / "data.json").unlink()

        # Run pipeline
        report = pipeline.run()
        self.assertEqual(report.files_deleted, 1)

        # Confirm data.json and its chunks are gone from DB
        self.assertIsNone(db.get_file("src/data.json"))
        self.assertEqual(len(mgr.get_file_chunks("src/data.json")), 0)

    def test_read_only_safety(self):
        """Ingestion must never modify repository file contents or timestamps."""
        target_file = self.repo_path / "src" / "math_ops.py"
        content_before = target_file.read_text(encoding="utf-8")
        mtime_before = target_file.stat().st_mtime

        db = self._create_db()
        mgr = IndexManager(db=db)
        pipeline = IngestionPipeline(repo_root=self.repo_path, index_manager=mgr)
        pipeline.run()

        content_after = target_file.read_text(encoding="utf-8")
        mtime_after = target_file.stat().st_mtime

        self.assertEqual(content_before, content_after)
        self.assertEqual(mtime_before, mtime_after)


if __name__ == "__main__":
    unittest.main()
