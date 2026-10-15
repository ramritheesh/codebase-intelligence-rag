"""Deterministic relevance and abstention engine for codebase question answering.

Evaluates query entities, indexed symbols, and retrieval confidence to detect
unsupported questions, partial evidence, contradictory evidence, and unanswerable queries
without rejecting valid natural-language paraphrases.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from src.indexing.metadata_db import MetadataDB
from src.retrieval.models import SearchResult

logger = logging.getLogger(__name__)

# Standard English stop words and query scaffolding terms
STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it", "its",
    "itself", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "shouldn't", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "were", "weren't", "what", "when", "where",
    "which", "while", "who", "whom", "why", "with", "won't", "would", "wouldn't",
    "you", "your", "yours", "yourself", "yourselves",
    # Question scaffolding verbs, meta-nouns, and action descriptors
    "explain", "describe", "show", "tell", "implemented", "configured", "defined",
    "handled", "works", "work", "used", "use", "using", "uses", "find", "code",
    "file", "function", "class", "method", "system", "does", "where", "which",
    "manage", "manages", "managing", "setup", "set", "call", "calls", "calling",
    "step", "steps", "way", "ways", "check", "checks", "checking", "perform",
    "performs", "performing", "run", "runs", "running", "provide", "provides",
    "implementation", "definition", "configuration", "get", "gets", "look", "looks",
    "create", "creates", "creating", "handle", "handles", "incoming", "incoming",
}

# Known architectural / software concept stems mapping inflected forms to canonical roots
COMMON_TECH_STEMS: Dict[str, str] = {
    "authenticat": "auth",
    "authoriz": "auth",
    "cryptograph": "crypto",
    "encrypt": "crypto",
    "hash": "hash",
    "passwords": "password",
    "tokens": "token",
    "expir": "exp",
    "connections": "connection",
    "databases": "db",
    "endpoints": "route",
    "routes": "route",
    "routing": "route",
    "settings": "config",
    "constants": "settings",
    "pools": "pool",
    "pooling": "pool",
    "signatures": "signature",
    "validat": "valid",
    "verif": "valid",
    "compare": "compare",
    "comparing": "compare",
}

# External technology / third-party service names that require strict repository presence
KNOWN_EXTERNAL_SYSTEMS: Set[str] = {
    "redis", "stripe", "kafka", "graphql", "kubernetes", "k8s", "celery",
    "postgres", "postgresql", "mysql", "mongodb", "mongo", "aws", "docker",
    "elasticsearch", "rabbitmq", "dynamodb", "s3", "pubsub", "grpc", "memcached",
}


class AbstentionReason(str, Enum):
    """Specific reason why abstention or caution was triggered."""
    NONE = "none"
    EMPTY_RETRIEVAL = "empty_retrieval"
    LOW_RELEVANCE_SCORE = "low_relevance_score"
    UNSUPPORTED_ENTITY = "unsupported_entity"
    PARTIAL_EVIDENCE = "partial_evidence"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    GENUINELY_UNANSWERABLE = "genuinely_unanswerable"


@dataclass
class AbstentionDecision:
    """Decision produced by the deterministic relevance engine."""
    should_abstain: bool
    reason: AbstentionReason
    explanation: str
    matched_entities: List[str] = field(default_factory=list)
    missing_entities: List[str] = field(default_factory=list)
    contradiction_details: Optional[str] = None
    is_partial: bool = False
    evidence_score: float = 0.0


def stem_token(token: str) -> str:
    """Normalize English code/technical token to its root morphological stem."""
    t = token.lower()

    # Never strip characters from known external systems or acronyms
    if t in KNOWN_EXTERNAL_SYSTEMS:
        return t

    # Direct dictionary stem
    for prefix, stem in COMMON_TECH_STEMS.items():
        if t.startswith(prefix) or t == prefix:
            return stem

    # Strip plurals
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("es") and len(t) > 4 and not t.endswith("ses"):
        t = t[:-2]
    elif t.endswith("s") and not t.endswith("ss") and not t.endswith("us") and len(t) > 3:
        # Don't strip 's' from words like redis or status
        if t not in {"redis", "status", "postgres", "tls"}:
            t = t[:-1]

    # Strip common suffixes
    for suffix in ("ation", "ition", "tion", "ting", "ted", "ing", "ment", "ness", "able", "ible"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            t = t[:-len(suffix)]
            break

    return t


class AbstentionDetector:
    """Evaluates question entities and retrieved chunks to make deterministic abstention decisions."""

    def __init__(
        self,
        min_evidence_score: float = 0.015,
        entity_match_threshold: float = 0.5,
    ):
        self.min_evidence_score = min_evidence_score
        self.entity_match_threshold = entity_match_threshold

    def extract_query_entities(self, query: str) -> List[str]:
        """Extract meaningful subject tokens and noun entities from the query, normalized to stems."""
        raw_tokens = re.findall(r"[A-Za-z0-9_\-]+", query.lower())
        meaningful: List[str] = []
        for token in raw_tokens:
            if len(token) < 3:
                continue
            if token in STOP_WORDS:
                continue
            stemmed = stem_token(token)
            if stemmed not in meaningful:
                meaningful.append(stemmed)
        return meaningful

    def _token_matches_text(self, stem: str, text: str) -> bool:
        """Check if stem or its variants match in text."""
        text_lower = text.lower()
        return stem in text_lower

    def _check_entity_in_repository(self, entity_stem: str, db: MetadataDB) -> bool:
        """Check if an entity stem exists anywhere in the repository chunks or symbols."""
        try:
            cursor = db.conn.cursor()
            pattern = f"{entity_stem}*"
            cursor.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                (pattern,),
            )
            count = cursor.fetchone()[0]
            if count > 0:
                return True

            cursor.execute(
                "SELECT COUNT(*) FROM chunks WHERE symbol_name LIKE ? OR file_path LIKE ? OR content LIKE ?",
                (f"%{entity_stem}%", f"%{entity_stem}%", f"%{entity_stem}%"),
            )
            sym_count = cursor.fetchone()[0]
            return sym_count > 0
        except Exception as e:
            logger.debug("Database entity lookup failed: %s", e)
            return False

    def _detect_contradictions(self, evidence: List[SearchResult]) -> Optional[str]:
        """Detect conflicting statements or conflicting constants among top retrieved chunks."""
        if len(evidence) < 2:
            return None

        constant_patterns = [
            re.compile(r"([A-Z0-9_]{4,})\s*=\s*([0-9.]+|True|False|['\"][^'\"]+['\"])"),
        ]

        found_constants: Dict[str, Tuple[str, str]] = {}  # const_name -> (value, file_path)

        for chunk in evidence:
            for pattern in constant_patterns:
                for match in pattern.finditer(chunk.content):
                    const_name, const_val = match.group(1), match.group(2)
                    if const_name in found_constants:
                        old_val, old_file = found_constants[const_name]
                        if old_val != const_val and old_file != chunk.file_path:
                            return (
                                f"Conflicting values detected for constant '{const_name}': "
                                f"{old_val} (in {old_file}) vs {const_val} (in {chunk.file_path})"
                            )
                    else:
                        found_constants[const_name] = (const_val, chunk.file_path)

        return None

    def evaluate(
        self,
        query: str,
        retrieved_evidence: List[SearchResult],
        db: Optional[MetadataDB] = None,
    ) -> AbstentionDecision:
        """Deterministically evaluate if the retrieved evidence is sufficient to answer the query."""
        clean_query = query.strip()
        entities = self.extract_query_entities(clean_query)

        # 1. Empty query or zero retrieval
        if not clean_query or not retrieved_evidence:
            return AbstentionDecision(
                should_abstain=True,
                reason=AbstentionReason.EMPTY_RETRIEVAL,
                explanation="I do not have sufficient evidence in the repository to answer this question.",
                evidence_score=0.0,
            )

        top_score = retrieved_evidence[0].score

        # 2. Score threshold check
        if top_score < self.min_evidence_score:
            return AbstentionDecision(
                should_abstain=True,
                reason=AbstentionReason.LOW_RELEVANCE_SCORE,
                explanation=(
                    "Retrieval confidence score is below the minimum threshold. "
                    "The repository does not appear to contain relevant source code."
                ),
                evidence_score=top_score,
            )

        # 3. If query contains no meaningful tokens
        if not entities:
            return AbstentionDecision(
                should_abstain=True,
                reason=AbstentionReason.GENUINELY_UNANSWERABLE,
                explanation="The question does not contain identifiable code entities or operations.",
                evidence_score=top_score,
            )

        # 4. Check entity alignment against retrieved evidence
        combined_evidence_text = "\n".join(
            f"{c.file_path} {c.symbol_name or ''} {c.content}"
            for c in retrieved_evidence
        )

        matched_entities: List[str] = []
        missing_entities: List[str] = []

        for entity in entities:
            if self._token_matches_text(entity, combined_evidence_text):
                matched_entities.append(entity)
            else:
                missing_entities.append(entity)

        # 5. Check missing entities against repository index
        unsupported_repo_entities: List[str] = []
        if db is not None and missing_entities:
            for entity in missing_entities:
                if not self._check_entity_in_repository(entity, db):
                    unsupported_repo_entities.append(entity)

        # 6. Evaluation Logic:
        # Case A: An unsupported external system (e.g. redis, stripe, kafka) is in the query
        external_missing = [e for e in unsupported_repo_entities if e in KNOWN_EXTERNAL_SYSTEMS]
        if external_missing:
            missing_str = ", ".join(f"'{e}'" for e in external_missing)
            if matched_entities:
                explanation = (
                    f"The repository does not contain evidence for {missing_str}. "
                    f"Although code relating to {', '.join(matched_entities[:2])} was retrieved, "
                    f"it does not implement {missing_str}."
                )
            else:
                explanation = f"I do not have sufficient evidence in the repository regarding {missing_str}."

            return AbstentionDecision(
                should_abstain=True,
                reason=AbstentionReason.UNSUPPORTED_ENTITY,
                explanation=explanation,
                matched_entities=matched_entities,
                missing_entities=missing_entities,
                evidence_score=top_score,
            )

        # Case B: Zero matched entities and all entities are absent from repository
        if len(matched_entities) == 0 and len(unsupported_repo_entities) == len(entities):
            return AbstentionDecision(
                should_abstain=True,
                reason=AbstentionReason.GENUINELY_UNANSWERABLE,
                explanation="The question does not correspond to any known components or symbols in the repository.",
                matched_entities=[],
                missing_entities=missing_entities,
                evidence_score=top_score,
            )

        # Case C: Partial evidence (e.g. compound query where part is supported and part is missing in evidence)
        match_ratio = len(matched_entities) / len(entities) if entities else 0.0
        if 0 < match_ratio < self.entity_match_threshold and len(missing_entities) >= 1:
            return AbstentionDecision(
                should_abstain=False,
                reason=AbstentionReason.PARTIAL_EVIDENCE,
                explanation=(
                    f"Partial evidence found: retrieved code covers {', '.join(matched_entities)}, "
                    f"but lacks specific evidence for {', '.join(missing_entities)}."
                ),
                matched_entities=matched_entities,
                missing_entities=missing_entities,
                is_partial=True,
                evidence_score=top_score,
            )

        # Case D: Contradictory evidence
        contradiction = self._detect_contradictions(retrieved_evidence)
        if contradiction:
            return AbstentionDecision(
                should_abstain=False,
                reason=AbstentionReason.CONTRADICTORY_EVIDENCE,
                explanation=f"Contradictory evidence detected in repository: {contradiction}",
                matched_entities=matched_entities,
                missing_entities=missing_entities,
                contradiction_details=contradiction,
                evidence_score=top_score,
            )

        # Case E: Fully supported
        return AbstentionDecision(
            should_abstain=False,
            reason=AbstentionReason.NONE,
            explanation="Evidence is sufficient and relevant to answer the question.",
            matched_entities=matched_entities,
            missing_entities=missing_entities,
            evidence_score=top_score,
        )
