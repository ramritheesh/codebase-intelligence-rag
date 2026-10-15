"""Unit tests for dense vector retrieval and embedding persistence."""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.indexing.metadata_db import MetadataDB
from src.ingestion.models import CodeChunk, FileRecord
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.models import RetrievalMethod
from src.retrieval.vector import VectorRetriever


class TestVectorRetrieval(unittest.TestCase):
    """Verify dense semantic retrieval, cosine ranking, and corrupted vector handling."""

    def setUp(self):
        self.temp_db = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_db.name) / "test_vec.db"
        self.db = MetadataDB(db_path=self.db_path)
        self.embedder = LocalEmbedder.get_instance()
        self.retriever = VectorRetriever(db=self.db, embedder=self.embedder)

        # Populate test chunks
        f = FileRecord(
            file_path="security/passwords.py",
            file_hash="hash_pw",
            file_size_bytes=300,
            language="python",
            chunk_count=2,
        )
        self.db.upsert_file(f)

        self.c1 = CodeChunk.create(
            file_path="security/passwords.py",
            start_line=1,
            end_line=12,
            content="def hash_password(raw_password: str) -> str:\n    '''Hash user credentials using salted PBKDF2 algorithm.'''\n    salt = os.urandom(16)\n    return pbkdf2_hmac('sha256', raw_password, salt, 100000)",
            language="python",
            file_hash="hash_pw",
            symbol_name="hash_password",
            symbol_type="function",
            metadata={"docstring": "Hash user credentials using salted PBKDF2 algorithm."},
        )
        self.c2 = CodeChunk.create(
            file_path="security/passwords.py",
            start_line=13,
            end_line=25,
            content="def compute_fibonacci(n: int) -> int:\n    '''Compute the nth Fibonacci number recursively.'''\n    if n <= 1: return n\n    return compute_fibonacci(n - 1) + compute_fibonacci(n - 2)",
            language="python",
            file_hash="hash_pw",
            symbol_name="compute_fibonacci",
            symbol_type="function",
            metadata={"docstring": "Compute the nth Fibonacci number recursively."},
        )
        self.db.insert_chunks([self.c1, self.c2])

        # Generate and store embeddings
        embeddings = self.embedder.encode_chunks([self.c1, self.c2])
        self.db.save_embeddings(embeddings)

    def tearDown(self):
        self.db.close()
        self.temp_db.cleanup()

    def test_semantic_retrieval(self):
        """Natural language concept queries must rank the semantically relevant function first."""
        # Query uses words not in the function signature ("protect credentials with salt")
        results = self.retriever.search("how to protect credentials with salt and hashing", top_k=2)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].symbol_name, "hash_password")
        self.assertEqual(results[0].retrieval_method, RetrievalMethod.VECTOR)
        self.assertGreater(results[0].score, 0.4)

    def test_empty_query(self):
        """Empty query must return empty list."""
        self.assertEqual(self.retriever.search(""), [])
        self.assertEqual(self.retriever.search("   "), [])

    def test_empty_index(self):
        """Retriever on empty database must return empty list without crashing."""
        empty_temp = tempfile.TemporaryDirectory()
        empty_db = MetadataDB(db_path=Path(empty_temp.name) / "empty.db")
        empty_retriever = VectorRetriever(db=empty_db, embedder=self.embedder)

        res = empty_retriever.search("password hashing", top_k=5)
        self.assertEqual(res, [])

        empty_db.close()
        empty_temp.cleanup()

    def test_corrupted_embedding_handling(self):
        """Corrupted or truncated embedding BLOBs must be logged and skipped gracefully."""
        # Overwrite existing valid chunk embedding with a truncated 3-byte BLOB
        with self.db.conn:
            self.db.conn.execute(
                "UPDATE chunk_embeddings SET embedding = ? WHERE chunk_id = ?",
                (b"bad", self.c2.chunk_id),
            )

        chunk_ids, matrix = self.db.get_all_embeddings()
        self.assertNotIn(self.c2.chunk_id, chunk_ids)
        self.assertIn(self.c1.chunk_id, chunk_ids)
        self.assertEqual(matrix.shape[0], 1)  # Only the 1 uncorrupted embedding is loaded



if __name__ == "__main__":
    unittest.main()
