from django.db import models


class GeneratedImage(models.Model):
    """One image plus the prompt that made it. Phase 2 dataset images use this too."""

    SOURCE_GENERATED = "generated"
    SOURCE_DATASET = "dataset"
    SOURCE_CHOICES = [(SOURCE_GENERATED, "Generated"), (SOURCE_DATASET, "Dataset")]

    prompt = models.TextField()
    provider = models.CharField(max_length=32, blank=True)  # cloudflare / pollinations / horde
    model_name = models.CharField(max_length=128, blank=True)
    seed = models.BigIntegerField(null=True, blank=True)
    width = models.PositiveIntegerField(default=1024)
    height = models.PositiveIntegerField(default=1024)
    image = models.FileField(upload_to="generated/%Y/%m/", blank=True)
    thumb = models.FileField(upload_to="thumbs/%Y/%m/", blank=True)  # 512px WebP for grids
    image_url = models.URLField(max_length=500, blank=True)  # for externally hosted dataset images
    external_id = models.CharField(max_length=128, blank=True, db_index=True)  # DiffusionDB image name
    index_row = models.PositiveIntegerField(null=True, blank=True, unique=True)  # row in embeddings.npy
    source = models.CharField(max_length=16, choices=SOURCE_CHOICES, default=SOURCE_GENERATED)
    liked = models.BooleanField(default=False)
    embed_error = models.CharField(max_length=255, blank=True)  # last embedding failure, if any
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.pk}: {self.prompt[:60]}"

    @property
    def url(self):
        return self.image.url if self.image else self.image_url

    @property
    def thumb_url(self):
        return self.thumb.url if self.thumb else self.url

    @property
    def aspect_ratio(self):
        return f"{self.width} / {self.height}"
