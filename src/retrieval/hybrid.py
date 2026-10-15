"""Hybrid retriever orchestrating keyword search, dense vector search, and RRF fusion."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from src.indexing.metadata_db import MetadataDB
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.fusion import ReciprocalRankFusion, DEFAULT_RRF_K
from src.retrieval.keyword import KeywordRetriever
from src.retrieval.models import RetrievalMethod, SearchResult
from src.retrieval.vector import VectorRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Unified retrieval coordinator supporting keyword, vector, and hybrid fusion retrieval."""

    def __init__(
        self,
        db: MetadataDB,
        embedder: Optional[LocalEmbedder] = None,
        default_rrf_k: int = DEFAULT_RRF_K,
    ):
        self.db = db
        self.embedder = embedder or LocalEmbedder.get_instance()
        self.keyword_retriever = KeywordRetriever(db=self.db)
        self.vector_retriever = VectorRetriever(db=self.db, embedder=self.embedder)
        self.fusion = ReciprocalRankFusion(k=default_rrf_k)

    def search_keyword(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Execute keyword-only retrieval."""
        return self.keyword_retriever.search(query=query, top_k=top_k)

    def search_vector(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Execute dense-vector-only retrieval."""
        return self.vector_retriever.search(query=query, top_k=top_k)

    def search(
        self,
        query: str,
        top_k: int = 10,
        rrf_k: Optional[int] = None,
        candidate_multiplier: int = 2,
    ) -> List[SearchResult]:
        """Execute hybrid retrieval combining keyword and vector rankings via RRF.
        
        Args:
            query: User search query.
            top_k: Final number of ranked results to return.
            rrf_k: Optional override for RRF smoothing constant.
            candidate_multiplier: Factor of top_k candidates to fetch from each component before fusion.
            
        Returns:
            List of SearchResult objects deduplicated and ranked by RRF score.
        """
        clean_query = query.strip()
        if not clean_query:
            return []

        fetch_k = max(top_k * candidate_multiplier, 15)

        # 1. Fetch keyword candidates
        kw_results = self.keyword_retriever.search(query=clean_query, top_k=fetch_k)

        # 2. Fetch vector candidates
        vec_results = self.vector_retriever.search(query=clean_query, top_k=fetch_k)

        # 3. Fuse rankings
        fusion_engine = self.fusion if rrf_k is None else ReciprocalRankFusion(k=rrf_k)
        ranked_inputs = {
            "keyword": kw_results,
            "vector": vec_results,
        }

        return fusion_engine.fuse(ranked_lists=ranked_inputs, top_k=top_k)
