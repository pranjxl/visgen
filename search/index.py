"""Brute-force vector search over the Phase 2 files. Phase 3 moves this into pgvector."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from django.conf import settings


@lru_cache(maxsize=1)
def load_embeddings() -> np.ndarray:
    return np.load(Path(settings.VISGEN_INDEX_DIR) / "embeddings.npy").astype(np.float32)


def top_k(query_vec: np.ndarray, k: int = 10, embeddings: np.ndarray | None = None):
    emb = load_embeddings() if embeddings is None else embeddings
    scores = emb @ query_vec
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]
