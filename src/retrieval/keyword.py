"""Keyword retrieval component powered by SQLite FTS5 with BM25 ranking."""

from __future__ import annotations

import logging
import re
from typing import List, Optional

from src.indexing.metadata_db import MetadataDB
from src.retrieval.models import RetrievalMethod, SearchResult

logger = logging.getLogger(__name__)


class KeywordRetriever:
    """Executes lexical search over indexed repository chunks using SQLite FTS5."""

    def __init__(self, db: MetadataDB):
        self.db = db

    def sanitize_query(self, raw_query: str) -> str:
        """Sanitize and format a natural language or code query for SQLite FTS5 syntax.
        
        Handles code identifiers with dots, underscores, camelCase, and special characters,
        preventing FTS5 syntax parse errors while maximizing recall for code tokens.
        
        Args:
            raw_query: Raw user query string.
            
        Returns:
            Sanitized FTS5 MATCH expression, or empty string if input contains no searchable terms.
        """
        stripped = raw_query.strip()
        if not stripped:
            return ""

        # Extract explicitly quoted phrases first (e.g. "def add")
        quoted_phrases = re.findall(r'"([^"]+)"', stripped)
        clean_text = re.sub(r'"[^"]+"', ' ', stripped)

        # Extract alphanumeric and underscore tokens (splitting on punctuation like ., (), -, etc.)
        tokens = re.findall(r"[A-Za-z0-9_]+", clean_text)

        # Build sub-expressions
        clauses: List[str] = []

        # 1. Add quoted exact phrases
        for phrase in quoted_phrases:
            phrase_clean = " ".join(re.findall(r"[A-Za-z0-9_]+", phrase))
            if phrase_clean:
                clauses.append(f'"{phrase_clean}"')

        # 2. Add individual tokens with prefix matching for short code prefixes
        for token in tokens:
            if len(token) >= 2:
                # Include exact token and prefix match
                clauses.append(f'"{token}"')
                clauses.append(f"{token}*")
            else:
                clauses.append(f'"{token}"')

        if not clauses:
            return ""

        # Combine terms with OR for high recall across file paths, symbols, and content
        return " OR ".join(clauses)

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Perform lexical keyword search.
        
        Args:
            query: User search query.
            top_k: Maximum number of ranked results.
            
        Returns:
            List of SearchResult objects sorted by BM25 relevance.
        """
        fts_query = self.sanitize_query(query)
        if not fts_query:
            return []

        raw_results = self.db.search_fts(fts_query=fts_query, limit=top_k)
        if not raw_results:
            return []

        results: List[SearchResult] = []
        for rank, (chunk, score) in enumerate(raw_results, 1):
            result = SearchResult.from_chunk(
                chunk=chunk,
                score=score,
                method=RetrievalMethod.KEYWORD,
                rank=rank,
                extra_metadata={"raw_query": query, "fts_query": fts_query},
            )
            results.append(result)

        return results
