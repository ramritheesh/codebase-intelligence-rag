"""Local dense vector embedder using Sentence Transformers."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from src.ingestion.models import CodeChunk

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class LocalEmbedder:
    """Manages local Sentence Transformers embedding model inference.
    
    Operates strictly offline using cached local weights (local_files_only=True)
    with zero external API calls or network downloads.
    """

    _instance: Optional[LocalEmbedder] = None

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self.model_name = model_name
        logger.info("Loading local embedding model '%s' (offline)...", self.model_name)
        self.model = SentenceTransformer(self.model_name, local_files_only=True)
        if hasattr(self.model, "get_embedding_dimension"):
            self.embedding_dim = self.model.get_embedding_dimension()
        else:
            self.embedding_dim = self.model.get_sentence_embedding_dimension()



    @classmethod
    def get_instance(cls, model_name: str = DEFAULT_MODEL_NAME) -> LocalEmbedder:
        """Get or initialize singleton embedder instance to prevent redundant weight reloads."""
        if cls._instance is None or cls._instance.model_name != model_name:
            cls._instance = cls(model_name=model_name)
        return cls._instance

    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        """L2 normalize a 1D or 2D vector array for cosine similarity."""
        if vector.ndim == 1:
            norm = np.linalg.norm(vector)
            return vector / max(norm, 1e-9)
        norms = np.linalg.norm(vector, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-9)
        return vector / norms

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a user query into an L2-normalized 1D vector."""
        clean_query = query.strip()
        if not clean_query:
            return np.zeros(self.embedding_dim, dtype=np.float32)

        raw_vec = self.model.encode(clean_query, convert_to_numpy=True)
        return self._normalize(raw_vec.astype(np.float32))

    def format_chunk_for_embedding(self, chunk: CodeChunk) -> str:
        """Format a code chunk with contextual metadata for dense semantic retrieval."""
        parts = [f"File: {chunk.file_path}"]
        if chunk.symbol_name:
            sym_type = chunk.symbol_type or "symbol"
            parts.append(f"{sym_type.capitalize()}: {chunk.symbol_name}")
        
        docstring = chunk.metadata.get("docstring")
        if docstring:
            parts.append(f"Docstring: {docstring.strip()}")

        parts.append(chunk.content)
        return "\n".join(parts)

    def encode_chunks(self, chunks: List[CodeChunk], batch_size: int = 32) -> Dict[str, np.ndarray]:
        """Encode a batch of CodeChunks into normalized float32 vectors.
        
        Returns:
            Dict mapping chunk_id to its 1D normalized float32 embedding vector.
        """
        if not chunks:
            return {}

        texts = [self.format_chunk_for_embedding(c) for c in chunks]
        raw_vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        norm_vecs = self._normalize(raw_vecs.astype(np.float32))

        return {chunk.chunk_id: norm_vecs[i] for i, chunk in enumerate(chunks)}
