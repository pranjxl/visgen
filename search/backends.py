"""Nearest-neighbour search. Postgres: pgvector HNSW. SQLite (local dev): NumPy brute force."""

from functools import lru_cache

import numpy as np
from django.db import connection, transaction
from pgvector.django import CosineDistance

from .models import ImageEmbedding


def nearest(vector, limit: int, offset: int = 0, exclude_id: int | None = None):
    """Return [(image_id, similarity)] ordered best first."""
    vector = np.asarray(vector, dtype=np.float32)
    if not np.isfinite(vector).all() or not vector.any():
        return []  # nothing meaningful to compare against
    if connection.vendor == "postgresql":
        return _nearest_pg(vector, limit, offset, exclude_id)
    return _nearest_numpy(vector, limit, offset, exclude_id)


def _nearest_pg(vector, limit, offset, exclude_id):
    qs = ImageEmbedding.objects.annotate(distance=CosineDistance("vector", vector)).order_by("distance")
    if exclude_id is not None:
        qs = qs.exclude(image_id=exclude_id)
    with transaction.atomic():
        with connection.cursor() as cur:
            # HNSW returns at most ef_search rows (default 40); raise it for deeper pages.
            cur.execute("SET LOCAL hnsw.ef_search = %s", [max(40, min(1000, offset + limit + 10))])
        rows = list(qs.values_list("image_id", "distance")[offset:offset + limit])
    return [(image_id, 1.0 - float(dist)) for image_id, dist in rows]


@lru_cache(maxsize=1)
def _numpy_matrix(count_key):
    ids, vecs = [], []
    for image_id, vec in ImageEmbedding.objects.values_list("image_id", "vector").iterator(chunk_size=2000):
        ids.append(image_id)
        vecs.append(np.asarray(vec, dtype=np.float32))
    if not ids:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 512), dtype=np.float32)
    return np.asarray(ids), np.stack(vecs)


def _nearest_numpy(vector, limit, offset, exclude_id):
    ids, mat = _numpy_matrix(ImageEmbedding.objects.count())
    if not len(ids):
        return []
    scores = mat @ vector
    order = np.argsort(-scores)
    out = []
    for i in order:
        if exclude_id is not None and ids[i] == exclude_id:
            continue
        out.append((int(ids[i]), float(scores[i])))
        if len(out) >= offset + limit:
            break
    return out[offset:]
