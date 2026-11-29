from django.db import models
from pgvector.django import VectorField

from gallery.models import GeneratedImage


class ImageEmbedding(models.Model):
    """CLIP image vector for one image. Postgres uses an HNSW cosine index on it (see migration)."""

    image = models.OneToOneField(
        GeneratedImage, on_delete=models.CASCADE, primary_key=True, related_name="embedding"
    )
    vector = VectorField(dimensions=512)

    def __str__(self):
        return f"embedding for image {self.image_id}"
