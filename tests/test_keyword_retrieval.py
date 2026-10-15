"""Unit tests for SQLite FTS5 KeywordRetriever."""

import tempfile
import unittest
from pathlib import Path

from src.indexing.metadata_db import MetadataDB
from src.ingestion.models import CodeChunk, FileRecord
from src.retrieval.keyword import KeywordRetriever
from src.retrieval.models import RetrievalMethod


class TestKeywordRetrieval(unittest.TestCase):
    """Verify FTS5 BM25 keyword retrieval, exact identifiers, and edge case safety."""

    def setUp(self):
        self.temp_db = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_db.name) / "test_kw.db"
        self.db = MetadataDB(db_path=self.db_path)
        self.retriever = KeywordRetriever(db=self.db)

        # Populate test chunks
        f = FileRecord(
            file_path="src/auth.py",
            file_hash="hash_auth",
            file_size_bytes=200,
            language="python",
            chunk_count=2,
        )
        self.db.upsert_file(f)

        c1 = CodeChunk.create(
            file_path="src/auth.py",
            start_line=1,
            end_line=10,
            content="class TokenValidator:\n    def validate_jwt(self, token: str) -> bool:\n        return True",
            language="python",
            file_hash="hash_auth",
            symbol_name="TokenValidator.validate_jwt",
            symbol_type="method",
            parent_symbol="TokenValidator",
        )
        c2 = CodeChunk.create(
            file_path="src/auth.py",
            start_line=11,
            end_line=20,
            content="def constant_time_compare(val_a: str, val_b: str) -> bool:\n    return val_a == val_b",
            language="python",
            file_hash="hash_auth",
            symbol_name="constant_time_compare",
            symbol_type="function",
        )
        self.db.insert_chunks([c1, c2])

    def tearDown(self):
        self.db.close()
        self.temp_db.cleanup()

    def test_exact_identifier_retrieval(self):
        """Exact function and class identifiers must be retrieved at Rank #1."""
        res = self.retriever.search("constant_time_compare", top_k=5)
        self.assertGreater(len(res), 0)
        self.assertEqual(res[0].symbol_name, "constant_time_compare")
        self.assertEqual(res[0].file_path, "src/auth.py")
        self.assertEqual(res[0].start_line, 11)
        self.assertEqual(res[0].end_line, 20)
        self.assertEqual(res[0].retrieval_method, RetrievalMethod.KEYWORD)

    def test_symbol_with_dot_syntax(self):
        """Dotted symbol queries like TokenValidator.validate_jwt must not cause FTS syntax errors."""
        res = self.retriever.search("TokenValidator.validate_jwt", top_k=5)
        self.assertGreater(len(res), 0)
        self.assertEqual(res[0].symbol_name, "TokenValidator.validate_jwt")

    def test_empty_and_whitespace_queries(self):
        """Empty or whitespace queries must safely return an empty list."""
        self.assertEqual(self.retriever.search(""), [])
        self.assertEqual(self.retriever.search("   "), [])
        self.assertEqual(self.retriever.search(" \t\n "), [])

    def test_punctuation_only_queries(self):
        """Queries containing only punctuation must not crash or trigger FTS5 syntax errors."""
        res = self.retriever.search("... ??? !!! @#$%^&*()", top_k=5)
        self.assertEqual(res, [])

    def test_empty_index(self):
        """Searching an empty database index must return an empty list without error."""
        empty_temp = tempfile.TemporaryDirectory()
        empty_db = MetadataDB(db_path=Path(empty_temp.name) / "empty.db")
        empty_retriever = KeywordRetriever(db=empty_db)

        res = empty_retriever.search("TokenValidator", top_k=5)
        self.assertEqual(res, [])

        empty_db.close()
        empty_temp.cleanup()


if __name__ == "__main__":
    unittest.main()
