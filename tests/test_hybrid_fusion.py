"""Unit tests for ReciprocalRankFusion algorithm and hybrid ranking."""

import unittest
from src.ingestion.models import CodeChunk
from src.retrieval.fusion import ReciprocalRankFusion
from src.retrieval.models import RetrievalMethod, SearchResult


class TestHybridFusion(unittest.TestCase):
    """Verify RRF mathematical correctness, deduplication, and edge cases."""

    def setUp(self):
        self.fusion = ReciprocalRankFusion(k=60)

        # Create sample search results
        chunk_a = CodeChunk.create(
            file_path="auth/jwt.py",
            start_line=1,
            end_line=15,
            content="class TokenValidator: pass",
            language="python",
            file_hash="hash_a",
            symbol_name="TokenValidator",
        )
        chunk_b = CodeChunk.create(
            file_path="auth/refresh.py",
            start_line=1,
            end_line=20,
            content="def refresh_token(): pass",
            language="python",
            file_hash="hash_b",
            symbol_name="refresh_token",
        )
        chunk_c = CodeChunk.create(
            file_path="utils/crypto.py",
            start_line=1,
            end_line=10,
            content="def hash_pwd(): pass",
            language="python",
            file_hash="hash_c",
            symbol_name="hash_pwd",
        )

        self.res_a_kw = SearchResult.from_chunk(chunk_a, score=0.9, method=RetrievalMethod.KEYWORD, rank=1)
        self.res_b_kw = SearchResult.from_chunk(chunk_b, score=0.8, method=RetrievalMethod.KEYWORD, rank=2)

        self.res_b_vec = SearchResult.from_chunk(chunk_b, score=0.85, method=RetrievalMethod.VECTOR, rank=1)
        self.res_c_vec = SearchResult.from_chunk(chunk_c, score=0.75, method=RetrievalMethod.VECTOR, rank=2)
        self.res_a_vec = SearchResult.from_chunk(chunk_a, score=0.60, method=RetrievalMethod.VECTOR, rank=3)

    def test_rrf_mathematical_scoring(self):
        """RRF score must match the exact sum of 1 / (k + rank) across systems."""
        # chunk_a: rank 1 in keyword (1/(60+1) = 1/61), rank 3 in vector (1/(60+3) = 1/63)
        expected_score_a = round((1.0 / 61.0) + (1.0 / 63.0), 6)

        # chunk_b: rank 2 in keyword (1/62), rank 1 in vector (1/61)
        expected_score_b = round((1.0 / 62.0) + (1.0 / 61.0), 6)

        ranked_lists = {
            "keyword": [self.res_a_kw, self.res_b_kw],
            "vector": [self.res_b_vec, self.res_c_vec, self.res_a_vec],
        }

        fused = self.fusion.fuse(ranked_lists, top_k=5)

        self.assertEqual(len(fused), 3)  # a, b, c deduplicated
        fused_scores = {r.chunk_id: r.score for r in fused}

        self.assertAlmostEqual(fused_scores[self.res_a_kw.chunk_id], expected_score_a, places=5)
        self.assertAlmostEqual(fused_scores[self.res_b_kw.chunk_id], expected_score_b, places=5)

    def test_deduplication_and_component_ranks(self):
        """Candidates appearing in multiple systems must be deduplicated and have rank provenance recorded."""
        ranked_lists = {
            "keyword": [self.res_a_kw],
            "vector": [self.res_a_vec],
        }

        fused = self.fusion.fuse(ranked_lists, top_k=5)

        self.assertEqual(len(fused), 1)  # Deduplicated to 1 item
        item = fused[0]
        self.assertEqual(item.chunk_id, self.res_a_kw.chunk_id)
        self.assertIn("rrf_ranks", item.metadata)
        self.assertEqual(item.metadata["rrf_ranks"]["keyword"], 1)
        self.assertEqual(item.metadata["rrf_ranks"]["vector"], 1)

    def test_single_retriever_empty_input(self):
        """If one retriever returns empty results, the other system's rankings must still fuse cleanly."""
        ranked_lists = {
            "keyword": [self.res_a_kw],
            "vector": [],
        }

        fused = self.fusion.fuse(ranked_lists, top_k=5)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].chunk_id, self.res_a_kw.chunk_id)
        self.assertAlmostEqual(fused[0].score, round(1.0 / 61.0, 6), places=5)

    def test_all_empty_inputs(self):
        """Empty input dictionary must return empty list."""
        self.assertEqual(self.fusion.fuse({}, top_k=5), [])
        self.assertEqual(self.fusion.fuse({"kw": [], "vec": []}, top_k=5), [])

    def test_top_k_truncation(self):
        """Final output must respect top_k limit."""
        ranked_lists = {
            "keyword": [self.res_a_kw, self.res_b_kw],
            "vector": [self.res_b_vec, self.res_c_vec],
        }
        fused = self.fusion.fuse(ranked_lists, top_k=2)
        self.assertEqual(len(fused), 2)


if __name__ == "__main__":
    unittest.main()
