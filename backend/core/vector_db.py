"""A small in-memory vector index for ONE research run.

Each RAG pass builds its own VectorDBWrapper and drops it when it returns. Two requests that run at the same time
therefore never see each other's chunks, and nothing is written to disk (no shared files, no pickle).

Why not one shared index: the API runs up to 5 research runs in parallel threads. With one index that every request
reset, request B wiped request A's chunks halfway through A's run, and A could end up citing B's papers.

Embeddings come from utilities.get_embedding (local sentence-transformers or Gemini, see EMBEDDING_PROVIDER).
"""
import logging
import time
from typing import Any, Dict, List, Set, Tuple

import faiss
import numpy as np

from .utilities import DIMENSION, EMBEDDING_PROVIDER, get_embedding, preload_embedding_model

logger = logging.getLogger(__name__)


def warm_up_embeddings() -> None:
    """Loads the local embedding model now (at startup), so the first request does not pay for it."""
    preload_embedding_model()  # no-op unless EMBEDDING_PROVIDER is "local"


class VectorDBWrapper:
    """Cosine-similarity search (FAISS IndexFlatIP over L2-normalised vectors) over the chunks of one run."""

    def __init__(self, dimension: int = DIMENSION):
        self.dimension = dimension
        self.index: faiss.Index = faiss.IndexFlatIP(dimension)
        self.text_store: List[Dict[str, Any]] = []  # row i of the index is text_store[i]
        self._texts: Set[str] = set()

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Embeds and stores the chunks whose text is not stored yet. Blank chunks and failed embeddings are skipped."""
        new_embeddings = []
        new_chunks = []

        for chunk in chunks:
            text = (chunk.get("text") or "").strip()
            if not text or text in self._texts:
                continue
            emb = get_embedding(text)  # uses the active provider
            if not np.all(emb == 0):
                new_embeddings.append(emb)
                new_chunks.append(chunk)
                self._texts.add(text)

            # Only pause when using the API, to avoid burst limits; the local model needs no delay
            if EMBEDDING_PROVIDER == "gemini":
                time.sleep(0.1)

        if new_embeddings:
            self.index.add(np.array(new_embeddings, dtype=np.float32))
            self.text_store.extend(new_chunks)
            logger.info(f'[VectorDB] Added {len(new_chunks)} new chunks.')

    def search(self, query: str, k: int = 20) -> List[Tuple[Dict[str, Any], float]]:
        """The k stored chunks most similar to the query, best first, as (chunk, cosine score)."""
        if self.index.ntotal == 0:
            return []

        query_embedding = get_embedding(query).reshape(1, -1)
        if np.all(query_embedding == 0):
            logger.error('[VectorDB ERROR] Invalid query embedding.')
            return []

        k_actual = min(k, self.index.ntotal)
        scores, rows = self.index.search(np.asarray(query_embedding, dtype=np.float32), k_actual)
        return [(self.text_store[row], float(score)) for score, row in zip(scores[0], rows[0])]
