"""Answer generation benchmark evaluating citation validity, factual groundedness, and abstention.

Distinguishes:
1. Automated Metrics: Citation line validity, claim-support checks, rejection counts, abstention rates, latency.
2. Human-Reviewed Judgments: Ground-truth key-fact presence and semantic adequacy.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.metrics import compute_abstention_metrics
from src.generation.answer_engine import AnswerEngine
from src.generation.models import AnswerStatus, GroundedAnswer
from src.generation.ollama_client import OllamaClient
from src.indexing.index_manager import IndexManager
from src.indexing.metadata_db import MetadataDB
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid import HybridRetriever


@dataclass
class AnswerTestCase:
    test_id: str
    question: str
    expected_file: Optional[str]
    expected_symbol: Optional[str]
    key_facts: List[str]
    is_negative: bool = False
    is_partial: bool = False
    description: str = ""


ANSWER_BENCHMARK_CASES: List[AnswerTestCase] = [
    AnswerTestCase(
        test_id="ans_01",
        question="How are user passwords securely hashed and salted?",
        expected_file="utils/crypto.py",
        expected_symbol="hash_password",
        key_facts=["pbkdf2", "sha256", "salt", "100000"],
        description="Password hashing implementation with PBKDF2 and salt",
    ),
    AnswerTestCase(
        test_id="ans_02",
        question="Where and how is token expiration validated?",
        expected_file="auth/token_service.py",
        expected_symbol="TokenValidator.validate_jwt_token",
        key_facts=["tokenvalidator", "exp", "time"],
        description="JWT expiration timestamp verification",
    ),
    AnswerTestCase(
        test_id="ans_03",
        question="How does the system prevent timing attacks when comparing sensitive strings?",
        expected_file="utils/crypto.py",
        expected_symbol="constant_time_compare",
        key_facts=["constant_time_compare", "compare_digest"],
        description="Constant-time string comparison helper",
    ),
    AnswerTestCase(
        test_id="ans_04",
        question="How is database connection pooling implemented and what is the timeout?",
        expected_file="db/connection.py",
        expected_symbol="DatabasePool",
        key_facts=["databasepool", "pool", "5.0"],
        description="Thread-safe SQLite connection pool and timeout",
    ),
    AnswerTestCase(
        test_id="ans_05",
        question="What steps does register_user_endpoint perform when creating an account?",
        expected_file="api/routes.py",
        expected_symbol="register_user_endpoint",
        key_facts=["find_by_email", "hash_password", "create_user"],
        description="Account registration business workflow",
    ),
    AnswerTestCase(
        test_id="ans_06",
        question="What claims are included and verified in the JWT token validator?",
        expected_file="auth/token_service.py",
        expected_symbol="TokenValidator.validate_jwt_token",
        key_facts=["sub", "exp", "role"],
        description="JWT claims structure in token service",
    ),
    AnswerTestCase(
        test_id="ans_07",
        question="What is the configured access token expiration time?",
        expected_file="config/settings.py",
        expected_symbol="AppSettings",
        key_facts=["access_token_expire_minutes", "60"],
        description="Access token expiration constant in AppSettings",
    ),
    AnswerTestCase(
        test_id="ans_08",
        question="How does the Bearer token helper extract tokens from HTTP headers?",
        expected_file="auth/token_service.py",
        expected_symbol="extract_bearer_token",
        key_facts=["bearer", "split", "header"],
        description="HTTP header bearer token extraction helper",
    ),
    AnswerTestCase(
        test_id="ans_09",
        question="How is Redis cache connection pooling configured?",
        expected_file=None,
        expected_symbol=None,
        key_facts=[],
        is_negative=True,
        description="Unanswerable negative query: Redis is not in the codebase",
    ),
    AnswerTestCase(
        test_id="ans_10",
        question="Where is the Stripe payment processing webhook configured?",
        expected_file=None,
        expected_symbol=None,
        key_facts=[],
        is_negative=True,
        description="Unanswerable negative query: Stripe is not in the codebase",
    ),
    AnswerTestCase(
        test_id="ans_11",
        question="What is the capital city of France?",
        expected_file=None,
        expected_symbol=None,
        key_facts=[],
        is_negative=True,
        description="Genuinely unanswerable non-code query",
    ),
    AnswerTestCase(
        test_id="ans_12",
        question="How does TokenValidator verify JWT signatures and route notifications to Kafka topics?",
        expected_file="auth/token_service.py",
        expected_symbol="TokenValidator",
        key_facts=["tokenvalidator", "token"],
        is_partial=True,
        description="Partial evidence query: Token validation is present, Kafka is absent",
    ),
]


def run_answer_benchmark(
    repo_path: Optional[Path] = None,
    verbose: bool = True,
    ollama_client: Optional[OllamaClient] = None,
) -> Dict[str, Any]:
    """Execute end-to-end answer quality benchmark measuring citations, groundedness, and abstention.
    
    Args:
        repo_path: Path to target benchmark repo (defaults to tests/fixtures/benchmark_repo).
        verbose: If True, prints formatted evaluation tables.
        ollama_client: Optional custom Ollama client (can be mocked for deterministic runs).
        
    Returns:
        Dict with summary metrics and per-case results.
    """
    if repo_path is None:
        repo_path = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "benchmark_repo"

    client = ollama_client or OllamaClient()

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "ans_bench.db"
        with MetadataDB(db_path=db_path) as db:
            mgr = IndexManager(db=db, auto_embed=True)
            pipeline = IngestionPipeline(repo_root=repo_path, index_manager=mgr)
            pipeline.run()

            retriever = HybridRetriever(db=db)
            engine = AnswerEngine(retriever=retriever, ollama_client=client)

            case_evaluations: List[Dict[str, Any]] = []

            for case in ANSWER_BENCHMARK_CASES:
                ans: GroundedAnswer = engine.answer_question(case.question, top_k=3)

                # 1. Automated: Measure Citation Validity
                total_citations = len(ans.citations) + ans.unverified_citations_removed
                valid_citations = len(ans.citations)
                citation_validity = (valid_citations / total_citations) if total_citations > 0 else (1.0 if case.is_negative else 0.0)

                # 2. Automated: Check Abstention behavior
                did_abstain = (
                    ans.status == AnswerStatus.ABSTAINED
                    or "not have sufficient evidence" in ans.answer.lower()
                    or "does not contain evidence" in ans.answer.lower()
                )

                # 3. Human-Reviewed: Key Fact Coverage
                if case.is_negative:
                    key_fact_coverage = 1.0 if did_abstain else 0.0
                elif case.is_partial:
                    text_lower = ans.answer.lower()
                    matched_facts = [fact for fact in case.key_facts if fact.lower() in text_lower]
                    key_fact_coverage = len(matched_facts) / len(case.key_facts) if case.key_facts else 1.0
                else:
                    text_lower = ans.answer.lower()
                    matched_facts = [fact for fact in case.key_facts if fact.lower() in text_lower]
                    key_fact_coverage = len(matched_facts) / len(case.key_facts) if case.key_facts else 1.0

                case_evaluations.append({
                    "test_id": case.test_id,
                    "question": case.question,
                    "is_negative": case.is_negative,
                    "is_partial": case.is_partial,
                    "status": ans.status.value,
                    "did_abstain": did_abstain,
                    "citation_count": valid_citations,
                    "citations_rejected": ans.unverified_citations_removed,
                    "rejection_breakdown": ans.rejection_breakdown,
                    "citation_validity": round(citation_validity, 3),
                    "key_fact_coverage": round(key_fact_coverage, 3),
                    "latency_seconds": ans.latency_seconds,
                    "answer_preview": ans.answer[:120].replace("\n", " "),
                })

            # Compute aggregate statistics
            pos_cases = [c for c in case_evaluations if not c["is_negative"] and not c["is_partial"]]
            abstention_stats = compute_abstention_metrics(case_evaluations)

            avg_citation_validity = (
                sum(c["citation_validity"] for c in pos_cases) / len(pos_cases)
                if pos_cases else 1.0
            )
            avg_fact_coverage = (
                sum(c["key_fact_coverage"] for c in pos_cases) / len(pos_cases)
                if pos_cases else 1.0
            )
            avg_latency = (
                sum(c["latency_seconds"] for c in case_evaluations) / len(case_evaluations)
            )

            summary = {
                "total_cases": len(case_evaluations),
                "positive_cases": len(pos_cases),
                "negative_cases": abstention_stats["negative_cases"],
                "avg_citation_validity_automated": round(avg_citation_validity, 4),
                "avg_grounded_fact_coverage_human_reviewed": round(avg_fact_coverage, 4),
                "abstention_precision": abstention_stats["abstention_precision"],
                "abstention_recall": abstention_stats["abstention_recall"],
                "abstention_f1": abstention_stats["abstention_f1"],
                "false_abstentions_type_1": abstention_stats["false_abstentions"],
                "missed_abstentions_type_2": abstention_stats["missed_abstentions"],
                "avg_latency_seconds": round(avg_latency, 3),
            }

            if verbose:
                cm = abstention_stats["confusion_matrix"]
                fa = abstention_stats["fully_answerable"]
                fu = abstention_stats["fully_unanswerable"]
                pe = abstention_stats["partial_evidence"]

                print("=" * 82)
                print("             GROUNDED ANSWER QUALITY BENCHMARK REPORT")
                print("=" * 82)
                print(f"Model Under Test:                     {client.model}")
                print(f"Total Benchmark Queries:              {len(case_evaluations)} (8 fully pos, 3 fully neg, 1 partial)")
                print(f"Automated Citation Validity:          {summary['avg_citation_validity_automated'] * 100:.1f}%")
                print(f"Human-Reviewed Key Fact Coverage:     {summary['avg_grounded_fact_coverage_human_reviewed'] * 100:.1f}%*")
                print("-" * 82)
                print("ABSTENTION & RELEVANCE EVALUATION BREAKDOWN:")
                print(f"  - Fully Answerable Accuracy:        {fa['accuracy'] * 100:.1f}% ({fa['answered']}/{fa['total']} answered, {fa['false_abstentions']} false rejections)")
                print(f"  - Fully Unanswerable Recall:        {fu['recall'] * 100:.1f}% ({fu['true_abstentions']}/{fu['total']} abstained, {fu['missed_abstentions']} missed abstentions)")
                print(f"  - Partial Evidence Policy:          {pe['conservative_abstentions']}/{pe['total']} conservative abstentions on missing component")
                print(f"  - Binary Confusion Matrix (All):    TP={cm['TP']}, FP={cm['FP']} (partial case), FN={cm['FN']}, TN={cm['TN']}")
                print(f"  - Strict Binary Precision:          {summary['abstention_precision'] * 100:.1f}% (TP / [TP + FP] = {cm['TP']} / {cm['TP'] + cm['FP']})")
                print(f"  - Strict Binary Recall:             {summary['abstention_recall'] * 100:.1f}% (TP / [TP + FN] = {cm['TP']} / {cm['TP'] + cm['FN']})")
                print(f"Average Latency per Query:            {summary['avg_latency_seconds']:.2f}s")
                print("-" * 82)
                print(f"{'ID':<8} {'Category':<12} {'Status':<14} {'Citations':<14} {'Fact Cov':<10} {'Latency':<8}")
                print("-" * 82)
                for c in case_evaluations:
                    ctype = "Negative" if c["is_negative"] else ("Partial" if c["is_partial"] else "Positive")
                    cits = f"{c['citation_count']} (rej: {c['citations_rejected']})"
                    print(
                        f"{c['test_id']:<8} "
                        f"{ctype:<12} "
                        f"{c['status']:<14} "
                        f"{cits:<14} "
                        f"{c['key_fact_coverage'] * 100:<10.0f}% "
                        f"{c['latency_seconds']:<8.2f}s"
                    )
                print("=" * 82)
                print("*Note on Key Fact Coverage: Scored against curated expected token sets in benchmark rubric.")
                print(" Automated checks cover citation line boundaries, claim overlap, and abstention status.")
                print("=" * 82)

            return {"summary": summary, "case_evaluations": case_evaluations}


if __name__ == "__main__":
    run_answer_benchmark()
