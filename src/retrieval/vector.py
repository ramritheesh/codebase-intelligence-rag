"""Dense vector retrieval component using local Sentence Transformers and cosine similarity."""

from __future__ import annotations

import logging
from typing import List, Optional
import numpy as np

from src.indexing.metadata_db import MetadataDB
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.models import RetrievalMethod, SearchResult

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Executes dense semantic vector search over code chunk embeddings."""

    def __init__(self, db: MetadataDB, embedder: Optional[LocalEmbedder] = None):
        self.db = db
        self.embedder = embedder or LocalEmbedder.get_instance()

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Perform dense semantic search using cosine similarity.
        
        Args:
            query: User natural language search query.
            top_k: Maximum number of results to return.
            
        Returns:
            List of SearchResult objects sorted by cosine similarity.
        """
        clean_query = query.strip()
        if not clean_query:
            return []

        # 1. Fetch all stored embeddings from SQLite
        chunk_ids, matrix = self.db.get_all_embeddings()
        if matrix.size == 0 or len(chunk_ids) == 0:
            logger.info("No embeddings available in database for vector search.")
            return []

        # 2. Encode query into normalized vector
        query_vec = self.embedder.encode_query(clean_query)

        # 3. Compute cosine similarities (dot product of L2-normalized vectors)
        similarities = np.dot(matrix, query_vec)

        # 4. Rank top-k candidates
        effective_k = min(top_k, len(chunk_ids))
        top_indices = np.argsort(-similarities)[:effective_k]

        selected_chunk_ids = [chunk_ids[i] for i in top_indices]
        chunks_map = self.db.get_chunks_by_ids(selected_chunk_ids)

        results: List[SearchResult] = []
        for rank, idx in enumerate(top_indices, 1):
            cid = chunk_ids[idx]
            chunk = chunks_map.get(cid)
            if not chunk:
                continue

            score = float(similarities[idx])
            result = SearchResult.from_chunk(
                chunk=chunk,
                score=score,
                method=RetrievalMethod.VECTOR,
                rank=rank,
                extra_metadata={"cosine_similarity": score},
            )
            results.append(result)

        return results
