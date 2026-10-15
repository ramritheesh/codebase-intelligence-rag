"""Reciprocal Rank Fusion (RRF) for combining multiple retrieval rankings."""

from __future__ import annotations

from typing import Dict, List, Optional
from src.retrieval.models import RetrievalMethod, SearchResult

DEFAULT_RRF_K = 60


class ReciprocalRankFusion:
    """Merges multiple ranked lists of SearchResults using Reciprocal Rank Fusion (RRF).
    
    Formula:
        RRF_Score(d) = sum_{m in M} (1 / (k + rank_m(d)))
        
    Where:
        - M is the set of retrieval methods (e.g. Keyword, Vector).
        - rank_m(d) is the 1-indexed rank of document d in method m.
        - k is a smoothing constant (standard default: 60).
    """

    def __init__(self, k: int = DEFAULT_RRF_K):
        self.k = k

    def fuse(
        self,
        ranked_lists: Dict[str, List[SearchResult]],
        top_k: int = 10,
    ) -> List[SearchResult]:
        """Fuse multiple ranked lists into a single deduplicated, re-ranked list.
        
        Args:
            ranked_lists: Dict mapping retriever name (e.g. 'keyword', 'vector') to ranked SearchResult list.
            top_k: Maximum number of merged results to return.
            
        Returns:
            List of SearchResult objects with combined RRF scores, sorted descending.
        """
        if not ranked_lists:
            return []

        # Accumulators
        rrf_scores: Dict[str, float] = {}
        component_ranks: Dict[str, Dict[str, int]] = {}
        best_instances: Dict[str, SearchResult] = {}

        # 1. Calculate reciprocal ranks for each system
        for system_name, results in ranked_lists.items():
            for rank, result in enumerate(results, 1):
                cid = result.chunk_id

                # Save a representative SearchResult instance for metadata and content
                if cid not in best_instances:
                    best_instances[cid] = result

                # Compute contribution: 1.0 / (k + rank)
                contribution = 1.0 / (self.k + rank)
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + contribution

                if cid not in component_ranks:
                    component_ranks[cid] = {}
                component_ranks[cid][system_name] = rank

        if not rrf_scores:
            return []

        # 2. Sort candidates descending by RRF score
        sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        effective_k = min(top_k, len(sorted_cids))

        # 3. Assemble final SearchResult list
        fused_results: List[SearchResult] = []
        for rank, cid in enumerate(sorted_cids[:effective_k], 1):
            base = best_instances[cid]
            final_score = rrf_scores[cid]
            meta = dict(base.metadata)
            meta["rrf_ranks"] = component_ranks[cid]

            fused = SearchResult(
                chunk_id=base.chunk_id,
                file_path=base.file_path,
                start_line=base.start_line,
                end_line=base.end_line,
                content=base.content,
                language=base.language,
                symbol_name=base.symbol_name,
                symbol_type=base.symbol_type,
                parent_symbol=base.parent_symbol,
                score=round(final_score, 6),
                rank=rank,
                retrieval_method=RetrievalMethod.HYBRID,
                metadata=meta,
            )
            fused_results.append(fused)

        return fused_results
