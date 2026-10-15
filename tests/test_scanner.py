"""Unit tests for repository file scanner and ignore rules."""

import tempfile
import unittest
from pathlib import Path

from src.ingestion.scanner import RepositoryScanner


class TestRepositoryScanner(unittest.TestCase):
    """Verify repository scanning, filtering, and gitignore enforcement."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_empty_repository(self):
        """Empty repository should yield zero scanned files without errors."""
        scanner = RepositoryScanner(repo_root=self.repo_dir)
        files, metrics, reasons = scanner.scan()
        self.assertEqual(len(files), 0)
        self.assertEqual(metrics["scanned"], 0)
        self.assertEqual(metrics["valid"], 0)

    def test_respects_gitignore(self):
        """Files and directories listed in .gitignore must be excluded."""
        # Create files
        (self.repo_dir / ".gitignore").write_text("*.log\nbuild/\n!keep.log\n", encoding="utf-8")
        (self.repo_dir / "app.py").write_text("print('hello')", encoding="utf-8")
        (self.repo_dir / "debug.log").write_text("error at line 1", encoding="utf-8")
        (self.repo_dir / "keep.log").write_text("keep this log", encoding="utf-8")
        
        build_dir = self.repo_dir / "build"
        build_dir.mkdir()
        (build_dir / "artifact.txt").write_text("build artifact", encoding="utf-8")

        scanner = RepositoryScanner(repo_root=self.repo_dir)
        files, metrics, reasons = scanner.scan()

        rel_paths = {f.relative_path for f in files}
        self.assertIn("app.py", rel_paths)
        self.assertIn("keep.log", rel_paths)       # Negated rule allows keep.log
        self.assertNotIn("debug.log", rel_paths)   # Matched by *.log
        self.assertNotIn("build/artifact.txt", rel_paths)  # Matched by build/

    def test_excludes_default_ignored_directories(self):
        """Default directories like .git, node_modules, and __pycache__ must be ignored."""
        (self.repo_dir / "main.py").write_text("import os", encoding="utf-8")

        for bad_dir in [".git", "node_modules", "venv", "__pycache__", ".pytest_cache"]:
            d = self.repo_dir / bad_dir
            d.mkdir(parents=True, exist_ok=True)
            (d / "dummy.py").write_text("print('bad')", encoding="utf-8")

        scanner = RepositoryScanner(repo_root=self.repo_dir)
        files, metrics, reasons = scanner.scan()

        rel_paths = {f.relative_path for f in files}
        self.assertEqual(rel_paths, {"main.py"})

    def test_excludes_secret_files(self):
        """Secret files must be caught and excluded from indexing."""
        (self.repo_dir / "main.py").write_text("x = 1", encoding="utf-8")
        (self.repo_dir / ".env").write_text("SECRET=12345", encoding="utf-8")
        (self.repo_dir / ".env.local").write_text("DB_PASS=xyz", encoding="utf-8")
        (self.repo_dir / "server.pem").write_text("-----BEGIN CERTIFICATE-----", encoding="utf-8")

        scanner = RepositoryScanner(repo_root=self.repo_dir)
        files, metrics, reasons = scanner.scan()

        rel_paths = {f.relative_path for f in files}
        self.assertIn("main.py", rel_paths)
        self.assertNotIn(".env", rel_paths)
        self.assertNotIn(".env.local", rel_paths)
        self.assertNotIn("server.pem", rel_paths)
        self.assertEqual(metrics["secret"], 3)

    def test_oversized_file_handling(self):
        """Files exceeding max_file_size_bytes must be safely skipped."""
        small_file = self.repo_dir / "small.py"
        small_file.write_text("a = 10", encoding="utf-8")

        large_file = self.repo_dir / "large.py"
        large_file.write_text("x = 1\n" * 2000, encoding="utf-8")  # ~8 KB

        # Limit to 500 bytes
        scanner = RepositoryScanner(repo_root=self.repo_dir, max_file_size_bytes=500)
        files, metrics, reasons = scanner.scan()

        rel_paths = {f.relative_path for f in files}
        self.assertIn("small.py", rel_paths)
        self.assertNotIn("large.py", rel_paths)
        self.assertEqual(metrics["oversized"], 1)

    def test_binary_file_exclusion(self):
        """Compiled or binary files must be excluded."""
        (self.repo_dir / "script.py").write_text("pass", encoding="utf-8")
        (self.repo_dir / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
        (self.repo_dir / "library.so").write_bytes(b"\x7fELF\x02\x01\x01")

        scanner = RepositoryScanner(repo_root=self.repo_dir)
        files, metrics, reasons = scanner.scan()

        rel_paths = {f.relative_path for f in files}
        self.assertEqual(rel_paths, {"script.py"})
        self.assertEqual(metrics["binary"], 2)


if __name__ == "__main__":
    unittest.main()
