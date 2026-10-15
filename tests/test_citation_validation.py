"""Unit tests for citation validation, range clamping, and claim-level support verification."""

from __future__ import annotations

import unittest

from src.generation.citation_verifier import CitationVerifier
from src.generation.models import GroundedAnswer, AnswerStatus
from src.retrieval.models import RetrievalMethod, SearchResult


class TestCitationValidation(unittest.TestCase):
    """Test suite covering malformed, fabricated, overlapping citations and claim support."""

    def setUp(self):
        self.verifier = CitationVerifier(line_tolerance=3)
        self.sample_chunks = [
            SearchResult(
                chunk_id="chunk_crypto_01",
                file_path="utils/crypto.py",
                start_line=20,
                end_line=50,
                content=(
                    "def hash_password(password: str, salt: Optional[bytes] = None) -> tuple[str, str]:\n"
                    "    '''Hash password using PBKDF2 HMAC SHA256.'''\n"
                    "    if salt is None:\n"
                    "        salt = os.urandom(16)\n"
                    "    key = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, 100000)\n"
                    "    return key.hex(), salt.hex()"
                ),
                language="python",
                retrieval_method=RetrievalMethod.HYBRID,
                symbol_name="hash_password",
                score=0.95,
            ),
            SearchResult(
                chunk_id="chunk_db_01",
                file_path="db/connection.py",
                start_line=15,
                end_line=45,
                content=(
                    "class DatabasePool:\n"
                    "    '''SQLite connection pool with thread locking.'''\n"
                    "    def __init__(self, db_path: str, timeout: float = 5.0):\n"
                    "        self.db_path = db_path\n"
                    "        self.timeout = timeout\n"
                    "        self._lock = threading.Lock()"
                ),
                language="python",
                retrieval_method=RetrievalMethod.HYBRID,
                symbol_name="DatabasePool",
                score=0.90,
            ),
        ]

    def test_malformed_citation_ranges(self):
        """Malformed citation ranges (inverted, negative, or zero) must be rejected."""
        # Inverted range: start 45 > end 20
        ans_inverted = "Password is hashed using PBKDF2 [utils/crypto.py:45-20]."
        cits, rejected, breakdown = self.verifier.verify_citations(ans_inverted, self.sample_chunks)
        self.assertEqual(len(cits), 0)
        self.assertGreaterEqual(breakdown["malformed"], 1)

        # Negative or zero line
        ans_zero = "Password is hashed using PBKDF2 [utils/crypto.py:0-10]."
        cits, rejected, breakdown = self.verifier.verify_citations(ans_zero, self.sample_chunks)
        self.assertEqual(len(cits), 0)
        self.assertGreaterEqual(breakdown["malformed"], 1)

    def test_fabricated_citation_ranges(self):
        """Citations with non-existent files or out-of-bounds lines must be rejected."""
        # Non-existent file
        ans_fake_file = "Stripe webhook is configured here [payments/stripe.py:10-30]."
        cits, rejected, breakdown = self.verifier.verify_citations(ans_fake_file, self.sample_chunks)
        self.assertEqual(len(cits), 0)
        self.assertEqual(breakdown["fabricated_file"], 1)

        # Existing file but completely out-of-bounds line range (chunk is lines 20-50, citation is 500-550)
        ans_out_of_bounds = "Password hashing algorithm [utils/crypto.py:500-550]."
        cits, rejected, breakdown = self.verifier.verify_citations(ans_out_of_bounds, self.sample_chunks)
        self.assertEqual(len(cits), 0)
        self.assertEqual(breakdown["out_of_bounds"], 1)

    def test_partially_overlapping_citation_ranges(self):
        """Citations that partially overlap with chunk boundaries are safely clamped to substantiated lines."""
        # Chunk is 20-50. Citation cites 15-35 (starts 5 lines before chunk).
        ans_partial = "Password hashing implementation [utils/crypto.py:15-35]."
        cits, rejected, breakdown = self.verifier.verify_citations(ans_partial, self.sample_chunks)
        self.assertEqual(len(cits), 1)
        self.assertEqual(cits[0].start_line, 20)  # Clamped to chunk start
        self.assertEqual(cits[0].end_line, 35)
        self.assertIn("clamped", cits[0].verification_note.lower())

    def test_claim_level_support_verification(self):
        """Ensure displayed citations actually support the associated claims."""
        # Mismatched claim: sentence claims DatabasePool uses Redis, citing db/connection.py
        # But db/connection.py only implements SQLite and threading, not Redis!
        ans_hallucinated_claim = (
            "The database connection pool manages Redis caching and queues [db/connection.py:15-45]."
        )
        cits, rejected, breakdown = self.verifier.verify_citations(ans_hallucinated_claim, self.sample_chunks)
        self.assertEqual(len(cits), 0, "Citation must be rejected because chunk does NOT support Redis caching claim")
        self.assertEqual(breakdown["unsupported_claim"], 1)

        # Valid matching claim
        ans_valid_claim = (
            "The database connection pool is implemented by DatabasePool with thread locking [db/connection.py:15-45]."
        )
        cits_valid, rejected_valid, breakdown_valid = self.verifier.verify_citations(ans_valid_claim, self.sample_chunks)
        self.assertEqual(len(cits_valid), 1)
        self.assertTrue(cits_valid[0].supports_claim)
        self.assertEqual(breakdown_valid["unsupported_claim"], 0)

    def test_separation_of_citations_verified_from_factually_verified(self):
        """Data model must explicitly separate structural citation verification from factual infallibility."""
        answer = GroundedAnswer(
            query="How are passwords hashed?",
            answer="Passwords are hashed with PBKDF2.",
            status=AnswerStatus.ANSWERED,
            model_name="qwen2.5:0.5b",
            citations_verified=True,
            factually_verified=False,
        )

        self.assertTrue(answer.citations_verified, "Citations are structurally verified against chunk lines")
        self.assertFalse(answer.factually_verified, "Must never imply automated verification proves factual truth")


if __name__ == "__main__":
    unittest.main()
