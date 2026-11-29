from functools import lru_cache

import numpy as np
from django.conf import settings

from gallery.models import GeneratedImage

from .backends import nearest
from .encoder import get_encoder
from .models import ImageEmbedding


@lru_cache(maxsize=2048)
def _query_vector(normalised_query: str):
    return tuple(get_encoder().encode(normalised_query).tolist())


def query_vector(text: str) -> np.ndarray:
    return np.asarray(_query_vector(" ".join(text.lower().split())), dtype=np.float32)


def _page_bounds(page: int):
    size = settings.SEARCH_PAGE_SIZE
    page = max(1, min(page, settings.SEARCH_MAX_PAGES))
    return page, size, (page - 1) * size


def _hydrate(hits):
    """Turn [(image_id, score)] into image objects in the same order."""
    images = GeneratedImage.objects.in_bulk([i for i, _ in hits])
    return [(images[i], score) for i, score in hits if i in images]


def search(text: str, page: int = 1):
    page, size, offset = _page_bounds(page)
    text = text.strip()
    if not text:  # empty search: show the newest images
        imgs = list(GeneratedImage.objects.filter(embedding__isnull=False)[offset:offset + size + 1])
        return page, [(img, None) for img in imgs[:size]], len(imgs) > size
    hits = nearest(query_vector(text), limit=size + 1, offset=offset)
    return page, _hydrate(hits[:size]), len(hits) > size and page < settings.SEARCH_MAX_PAGES


def similar(image_id: int, page: int = 1):
    page, size, offset = _page_bounds(page)
    try:
        vec = ImageEmbedding.objects.get(image_id=image_id).vector
    except ImageEmbedding.DoesNotExist:
        return page, [], False
    hits = nearest(vec, limit=size + 1, offset=offset, exclude_id=image_id)
    return page, _hydrate(hits[:size]), len(hits) > size and page < settings.SEARCH_MAX_PAGES
