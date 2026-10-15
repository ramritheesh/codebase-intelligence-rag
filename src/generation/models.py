"""Data models for answer generation, citation verification, and grounded responses."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.retrieval.models import SearchResult


class AnswerStatus(str, Enum):
    """Execution status for answer synthesis."""
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    PARTIAL_EVIDENCE = "partial_evidence"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    SERVICE_UNAVAILABLE = "service_unavailable"


class Citation(BaseModel):
    """Represents a verified citation pointing to exact repository lines and symbol."""
    file_path: str = Field(..., description="Repository-relative file path")
    start_line: int = Field(..., ge=1, description="1-indexed starting line")
    end_line: int = Field(..., ge=1, description="1-indexed ending line")
    symbol_name: Optional[str] = Field(None, description="Symbol name if applicable")
    chunk_id: str = Field(..., description="Underlying retrieved chunk ID verifying this citation")
    excerpt: Optional[str] = Field(None, description="Short supporting code snippet")
    supports_claim: bool = Field(True, description="Whether the cited chunk substantively supports the associated claim sentence")
    claim_sentence: Optional[str] = Field(None, description="The specific claim sentence citing this location")
    verification_note: str = Field("Line range and file verified against indexed chunk", description="Verification explanation")


class GroundedAnswer(BaseModel):
    """Synthesized answer grounded in retrieved code evidence with verified citations.
    
    IMPORTANT ARCHITECTURAL DISTINCTION:
    - citations_verified: Structural and lexical confirmation that all cited files and line ranges
      exist in the indexed chunks and that claims do not contradict evidence.
    - factually_verified: Explicitly False by default. Automated verification of citations does NOT
      constitute mathematical proof of semantic truth. Factual certification requires human review.
    """
    query: str
    answer: str
    status: AnswerStatus
    citations: List[Citation] = Field(default_factory=list)
    retrieved_evidence: List[SearchResult] = Field(default_factory=list)
    model_name: str
    latency_seconds: float = 0.0
    unverified_citations_removed: int = 0
    citations_verified: bool = Field(False, description="True if citations were successfully verified against chunk boundaries")
    factually_verified: bool = Field(False, description="Always False for automated output; distinguishes citation validation from truth")
    abstention_reason: Optional[str] = None
    is_partial_evidence: bool = False
    contradiction_detected: Optional[str] = None
    rejection_breakdown: Dict[str, int] = Field(default_factory=dict, description="Counts of rejected citations by category")
    metadata: Dict[str, Any] = Field(default_factory=dict)
