"""Unit tests for Python AST parsing, exact line accuracy, and fallback chunking."""

import unittest
from src.ingestion.parsers.fallback import FallbackChunker
from src.ingestion.parsers.python_ast import PythonASTParser


SAMPLE_PYTHON_CODE = '''"""Module level docstring for testing."""

import os
from typing import List

GLOBAL_CONFIG = {"debug": True, "timeout": 30}


@dataclass
class UserService:
    """Service handling user operations."""
    db_conn: str

    def get_user(self, user_id: int) -> dict:
        """Fetch user by primary key."""
        return {"id": user_id, "name": "Alice"}

    @classmethod
    async def create_user(cls, username: str) -> bool:
        """Asynchronously create a user."""
        return True


def standalone_helper(x: int, y: int) -> int:
    """A standalone mathematical helper."""
    return x + y


if __name__ == "__main__":
    print("Testing UserService")
'''

SYNTAX_ERROR_PYTHON_CODE = '''def broken_function(:
    print("This has invalid syntax")
'''


class TestParsers(unittest.TestCase):
    """Verify syntax-aware parsing, line-number accuracy, and fallback behavior."""

    def setUp(self):
        self.py_parser = PythonASTParser()
        self.fallback = FallbackChunker(chunk_size_lines=10, overlap_lines=2)

    def test_python_ast_extraction(self):
        """Python parser must extract module doc, classes, methods, and functions with symbols."""
        file_path = "services/user_service.py"
        file_hash = "fake_hash_123"

        chunks = self.py_parser.parse(
            content=SAMPLE_PYTHON_CODE,
            file_path=file_path,
            file_hash=file_hash,
        )

        symbols = {c.symbol_name for c in chunks if c.symbol_name}
        self.assertIn("module_docstring", symbols)
        self.assertIn("UserService", symbols)
        self.assertIn("UserService.get_user", symbols)
        self.assertIn("UserService.create_user", symbols)
        self.assertIn("standalone_helper", symbols)

        # Verify method metadata
        method_chunk = next(c for c in chunks if c.symbol_name == "UserService.get_user")
        self.assertEqual(method_chunk.symbol_type, "method")
        self.assertEqual(method_chunk.parent_symbol, "UserService")
        self.assertIn("user_id", method_chunk.metadata.get("parameters", []))

        # Verify async method metadata
        async_chunk = next(c for c in chunks if c.symbol_name == "UserService.create_user")
        self.assertTrue(async_chunk.metadata.get("is_async"))

    def test_exact_line_number_accuracy(self):
        """Every chunk's start_line and end_line must exactly match the source slice."""
        lines = SAMPLE_PYTHON_CODE.splitlines()
        chunks = self.py_parser.parse(
            content=SAMPLE_PYTHON_CODE,
            file_path="test_lines.py",
            file_hash="hash_line_test",
        )

        for chunk in chunks:
            # Slicing lines 1-indexed: lines[start - 1 : end]
            expected_content = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
            self.assertEqual(
                chunk.content,
                expected_content,
                f"Mismatch for chunk {chunk.symbol_name} (lines {chunk.start_line}-{chunk.end_line})",
            )

    def test_syntax_error_fallback(self):
        """Code with syntax errors must not raise an unhandled exception and must use fallback."""
        chunks = self.py_parser.parse(
            content=SYNTAX_ERROR_PYTHON_CODE,
            file_path="broken.py",
            file_hash="hash_broken",
        )

        self.assertGreater(len(chunks), 0)
        chunk = chunks[0]
        self.assertEqual(chunk.file_path, "broken.py")
        self.assertIn("SyntaxError", chunk.metadata.get("fallback_reason", ""))
        self.assertEqual(chunk.start_line, 1)

    def test_fallback_chunker_window_accuracy(self):
        """Fallback chunker on markdown or text must maintain exact line ranges."""
        text = "\n".join([f"Line {i}: Documentation and notes" for i in range(1, 26)])
        lines = text.splitlines()

        chunks = self.fallback.parse(
            content=text,
            file_path="docs/guide.md",
            file_hash="hash_md",
            language="markdown",
        )

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            expected_slice = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
            self.assertEqual(chunk.content, expected_slice)
            self.assertEqual(chunk.language, "markdown")

    def test_deterministic_output(self):
        """Parsing identical content must produce identical chunk IDs and properties."""
        chunks1 = self.py_parser.parse(SAMPLE_PYTHON_CODE, "user.py", "hash1")
        chunks2 = self.py_parser.parse(SAMPLE_PYTHON_CODE, "user.py", "hash1")

        self.assertEqual(len(chunks1), len(chunks2))
        for c1, c2 in zip(chunks1, chunks2):
            self.assertEqual(c1.chunk_id, c2.chunk_id)
            self.assertEqual(c1.start_line, c2.start_line)
            self.assertEqual(c1.end_line, c2.end_line)
            self.assertEqual(c1.content, c2.content)


if __name__ == "__main__":
    unittest.main()
