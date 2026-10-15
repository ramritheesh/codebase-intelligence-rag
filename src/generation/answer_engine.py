"""Answer engine coordinating hybrid retrieval, deterministic abstention, local Ollama generation, and citation verification."""

from __future__ import annotations

import logging
import time
from typing import List, Optional

from src.generation.abstention_detector import (
    AbstentionDecision,
    AbstentionDetector,
    AbstentionReason,
)
from src.generation.citation_verifier import CitationVerifier
from src.generation.models import AnswerStatus, GroundedAnswer
from src.generation.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaTimeoutError,
)
from src.generation.prompt_builder import PromptBuilder
from src.ingestion.secret_detector import sanitize_content
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.models import SearchResult

logger = logging.getLogger(__name__)

DEFAULT_MIN_SCORE_THRESHOLD = 0.015


class AnswerEngine:
    """End-to-end question answering engine for local codebases."""

    def __init__(
        self,
        retriever: HybridRetriever,
        ollama_client: Optional[OllamaClient] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        citation_verifier: Optional[CitationVerifier] = None,
        abstention_detector: Optional[AbstentionDetector] = None,
        min_evidence_score: float = DEFAULT_MIN_SCORE_THRESHOLD,
    ):
        self.retriever = retriever
        self.ollama_client = ollama_client or OllamaClient()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.citation_verifier = citation_verifier or CitationVerifier()
        self.abstention_detector = abstention_detector or AbstentionDetector(
            min_evidence_score=min_evidence_score,
        )
        self.min_evidence_score = min_evidence_score

    def answer_question(
        self,
        query: str,
        top_k: int = 4,
        check_service: bool = True,
    ) -> GroundedAnswer:
        """Answer a code-related question grounded strictly in retrieved evidence.
        
        Args:
            query: User natural language question.
            top_k: Number of relevant code chunks to supply to the LLM.
            check_service: If True, checks Ollama availability before prompting.
            
        Returns:
            GroundedAnswer containing the answer text, verified citations, and raw evidence.
        """
        start_time = time.perf_counter()
        clean_query = query.strip()

        # 1. Handle empty queries
        if not clean_query:
            return GroundedAnswer(
                query=query,
                answer="Please provide a valid, non-empty question.",
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                citations=[],
                retrieved_evidence=[],
                model_name=self.ollama_client.model,
                latency_seconds=0.0,
                citations_verified=True,
                factually_verified=False,
            )

        # 2. Retrieve candidate evidence chunks using hybrid search
        evidence = self.retriever.search(clean_query, top_k=top_k)

        # 3. Deterministic relevance and abstention evaluation
        decision: AbstentionDecision = self.abstention_detector.evaluate(
            query=clean_query,
            retrieved_evidence=evidence,
            db=self.retriever.db,
        )

        if decision.should_abstain:
            duration = round(time.perf_counter() - start_time, 3)
            return GroundedAnswer(
                query=clean_query,
                answer=decision.explanation,
                status=AnswerStatus.ABSTAINED,
                citations=[],
                retrieved_evidence=evidence,
                model_name=self.ollama_client.model,
                latency_seconds=duration,
                citations_verified=True,
                factually_verified=False,
                abstention_reason=decision.reason.value,
                metadata={
                    "abstention_reason": decision.reason.value,
                    "missing_entities": decision.missing_entities,
                    "matched_entities": decision.matched_entities,
                    "top_evidence_score": decision.evidence_score,
                },
            )

        # 4. Check Ollama availability
        if check_service and not self.ollama_client.is_available():
            duration = round(time.perf_counter() - start_time, 3)
            return GroundedAnswer(
                query=clean_query,
                answer=(
                    "Local Ollama service is unavailable at http://127.0.0.1:11434. "
                    "Please ensure the Ollama daemon is running ('ollama serve'). "
                    "Relevant code chunks have been retrieved and are listed below."
                ),
                status=AnswerStatus.SERVICE_UNAVAILABLE,
                citations=[],
                retrieved_evidence=evidence,
                model_name=self.ollama_client.model,
                latency_seconds=duration,
                citations_verified=False,
                factually_verified=False,
            )

        # 5. Build prompt payload with anti-injection defenses
        user_prompt = self.prompt_builder.build_user_prompt(clean_query, evidence)

        # 6. Call local Ollama inference
        try:
            raw_answer = self.ollama_client.generate(
                prompt=user_prompt,
                system_prompt=self.prompt_builder.system_prompt,
            )
        except OllamaConnectionError as e:
            duration = round(time.perf_counter() - start_time, 3)
            return GroundedAnswer(
                query=clean_query,
                answer=f"Connection failure communicating with Ollama: {e}",
                status=AnswerStatus.SERVICE_UNAVAILABLE,
                citations=[],
                retrieved_evidence=evidence,
                model_name=self.ollama_client.model,
                latency_seconds=duration,
            )
        except OllamaTimeoutError as e:
            duration = round(time.perf_counter() - start_time, 3)
            return GroundedAnswer(
                query=clean_query,
                answer=f"Ollama inference timed out: {e}",
                status=AnswerStatus.SERVICE_UNAVAILABLE,
                citations=[],
                retrieved_evidence=evidence,
                model_name=self.ollama_client.model,
                latency_seconds=duration,
            )
        except OllamaError as e:
            duration = round(time.perf_counter() - start_time, 3)
            return GroundedAnswer(
                query=clean_query,
                answer=f"Ollama execution error: {e}",
                status=AnswerStatus.SERVICE_UNAVAILABLE,
                citations=[],
                retrieved_evidence=evidence,
                model_name=self.ollama_client.model,
                latency_seconds=duration,
            )

        # 7. Redact any sensitive tokens that might appear in answer
        clean_answer = sanitize_content(raw_answer)

        # 8. Extract and verify citations against retrieved chunks and claim support
        verified_citations, rejected_count, rejection_breakdown = self.citation_verifier.verify_citations(
            raw_answer=clean_answer,
            retrieved_chunks=evidence,
        )

        # 9. Classify status
        abstention_signals = [
            "do not have sufficient evidence",
            "not enough evidence",
            "no evidence in the repository",
            "cannot find evidence",
            "insufficient evidence",
        ]
        is_model_abstained = any(sig in clean_answer.lower() for sig in abstention_signals)

        if is_model_abstained:
            status = AnswerStatus.ABSTAINED
        elif decision.reason == AbstentionReason.PARTIAL_EVIDENCE:
            status = AnswerStatus.PARTIAL_EVIDENCE
        elif decision.reason == AbstentionReason.CONTRADICTORY_EVIDENCE:
            status = AnswerStatus.CONTRADICTORY_EVIDENCE
        else:
            status = AnswerStatus.ANSWERED

        duration = round(time.perf_counter() - start_time, 3)

        return GroundedAnswer(
            query=clean_query,
            answer=clean_answer,
            status=status,
            citations=verified_citations,
            retrieved_evidence=evidence,
            model_name=self.ollama_client.model,
            latency_seconds=duration,
            unverified_citations_removed=rejected_count,
            citations_verified=(rejected_count == 0 and len(verified_citations) > 0),
            factually_verified=False,
            is_partial_evidence=decision.is_partial,
            contradiction_detected=decision.contradiction_details,
            rejection_breakdown=rejection_breakdown,
            metadata={
                "evidence_count": len(evidence),
                "top_evidence_score": evidence[0].score if evidence else 0.0,
                "abstention_decision": decision.reason.value,
                "matched_entities": decision.matched_entities,
                "missing_entities": decision.missing_entities,
            },
        )
