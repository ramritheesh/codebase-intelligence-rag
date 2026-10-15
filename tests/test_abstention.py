"""Unit and integration tests for deterministic relevance and abstention detection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.generation.abstention_detector import (
    AbstentionDecision,
    AbstentionDetector,
    AbstentionReason,
)
from src.generation.answer_engine import AnswerEngine
from src.generation.models import AnswerStatus
from src.generation.ollama_client import OllamaClient
from src.indexing.index_manager import IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.models import RetrievalMethod, SearchResult


class MockOllamaClient(OllamaClient):
    """Deterministic mock client for testing AnswerEngine without network."""

    def __init__(self, response_text: str = "Mock answer"):
        super().__init__()
        self.response_text = response_text

    def is_available(self) -> bool:
        return True

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        return self.response_text


class TestAbstentionDetection(unittest.TestCase):
    """Test suite covering deterministic abstention, entity alignment, and contradiction detection."""

    @classmethod
    def setUpClass(cls):
        cls.fixture_repo = Path(__file__).resolve().parent / "fixtures" / "benchmark_repo"
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.temp_dir.name) / "test_abstention.db"

        cls.db = MetadataDB(db_path=cls.db_path)
        cls.db.__enter__()
        mgr = IndexManager(db=cls.db, auto_embed=True)
        pipeline = IngestionPipeline(repo_root=cls.fixture_repo, index_manager=mgr)
        pipeline.run()

        cls.retriever = HybridRetriever(db=cls.db)
        cls.detector = AbstentionDetector()

    @classmethod
    def tearDownClass(cls):
        cls.db.__exit__(None, None, None)
        cls.temp_dir.cleanup()

    def test_unsupported_feature_when_unrelated_code_retrieved(self):
        """Query asking about an unsupported technology (Redis) must trigger abstention even when generic DB chunks are retrieved."""
        query = "How is Redis cache connection pooling configured?"
        evidence = self.retriever.search(query, top_k=3)
        self.assertTrue(len(evidence) > 0, "Retriever returns generic database chunks")

        decision = self.detector.evaluate(query, evidence, db=self.db)
        self.assertTrue(decision.should_abstain)
        self.assertEqual(decision.reason, AbstentionReason.UNSUPPORTED_ENTITY)
        self.assertIn("redis", decision.missing_entities)
        self.assertIn("The repository does not contain evidence for 'redis'", decision.explanation)

        # End-to-end AnswerEngine behavior: must abstain without invoking LLM
        engine = AnswerEngine(retriever=self.retriever, ollama_client=MockOllamaClient())
        ans = engine.answer_question(query)
        self.assertEqual(ans.status, AnswerStatus.ABSTAINED)
        self.assertIn("redis", ans.answer.lower())

    def test_supported_feature_differing_wording_does_not_falsely_abstain(self):
        """A supported feature described with natural language terms must NOT trigger false abstention."""
        # Query uses "verify expiration and signature of tokens", while code has `validate_jwt_token`
        query = "How does the system verify expiration and signature of tokens?"
        evidence = self.retriever.search(query, top_k=3)
        self.assertTrue(len(evidence) > 0)

        decision = self.detector.evaluate(query, evidence, db=self.db)
        self.assertFalse(decision.should_abstain, "Must NOT abstain on valid natural-language paraphrase")
        self.assertIn("token", decision.matched_entities)

        # Also test password hashing with natural language paraphrase
        query2 = "How are user passwords securely hashed and salted?"
        evidence2 = self.retriever.search(query2, top_k=3)
        decision2 = self.detector.evaluate(query2, evidence2, db=self.db)
        self.assertFalse(decision2.should_abstain, "Must NOT abstain on password hashing question")

    def test_question_with_partial_evidence(self):
        """Query containing both supported and unsupported components must detect partial evidence."""
        # 'token' and 'jwt' are in auth/token_service.py, but 'kafka' is absent
        query = "How are JWT tokens verified and published to Kafka event topics?"
        evidence = self.retriever.search(query, top_k=3)

        decision = self.detector.evaluate(query, evidence, db=self.db)
        # Should identify that 'kafka' is missing from repository
        self.assertTrue(decision.should_abstain or decision.is_partial)
        self.assertIn("kafka", decision.missing_entities)

    def test_contradictory_evidence_detection(self):
        """When retrieved chunks define conflicting constants or settings, contradictory evidence is detected."""
        chunk1 = SearchResult(
            chunk_id="c1",
            file_path="config/settings.py",
            start_line=1,
            end_line=20,
            content="TOKEN_TIMEOUT = 300\nDATABASE_URL = 'sqlite:///:memory:'",
            language="python",
            retrieval_method=RetrievalMethod.HYBRID,
            score=0.9,
        )
        chunk2 = SearchResult(
            chunk_id="c2",
            file_path="config/legacy_settings.py",
            start_line=1,
            end_line=20,
            content="TOKEN_TIMEOUT = 60\nDATABASE_URL = 'sqlite:///:memory:'",
            language="python",
            retrieval_method=RetrievalMethod.HYBRID,
            score=0.8,
        )

        decision = self.detector.evaluate("What is the TOKEN_TIMEOUT setting?", [chunk1, chunk2], db=self.db)
        self.assertFalse(decision.should_abstain)
        self.assertEqual(decision.reason, AbstentionReason.CONTRADICTORY_EVIDENCE)
        self.assertIsNotNone(decision.contradiction_details)
        self.assertIn("TOKEN_TIMEOUT", decision.contradiction_details)

    def test_genuinely_unanswerable_question(self):
        """Completely out-of-scope or empty query must trigger abstention."""
        # Nonsensical or non-code query
        query = "What is the capital of Australia?"
        evidence = self.retriever.search(query, top_k=3)

        decision = self.detector.evaluate(query, evidence, db=self.db)
        self.assertTrue(decision.should_abstain)

    def test_false_abstentions_and_missed_abstentions_metrics(self):
        """Compute and assert false abstention (Type I) and missed abstention (Type II) rates."""
        # Curated ground truth list of 4 answerable and 2 unanswerable queries
        evaluation_set = [
            ("Where is TokenValidator defined?", False),  # Answerable
            ("Which function implements constant_time_compare?", False),  # Answerable
            ("How does DatabasePool manage SQLite connections?", False),  # Answerable
            ("How does hash_password work?", False),  # Answerable
            ("How is Redis caching configured?", True),  # Unanswerable
            ("Where is Stripe payment processing set up?", True),  # Unanswerable
        ]

        false_abstentions = 0  # Type I: answerable, but abstained
        missed_abstentions = 0  # Type II: unanswerable, but attempted to answer
        true_answers = 0
        true_abstentions = 0

        engine = AnswerEngine(retriever=self.retriever, ollama_client=MockOllamaClient())

        for q, should_abstain in evaluation_set:
            ans = engine.answer_question(q)
            did_abstain = (ans.status == AnswerStatus.ABSTAINED)

            if should_abstain:
                if did_abstain:
                    true_abstentions += 1
                else:
                    missed_abstentions += 1
            else:
                if did_abstain:
                    false_abstentions += 1
                else:
                    true_answers += 1

        self.assertEqual(false_abstentions, 0, "Must have zero false abstentions on answerable queries")
        self.assertEqual(missed_abstentions, 0, "Must have zero missed abstentions on negative queries")


if __name__ == "__main__":
    unittest.main()
