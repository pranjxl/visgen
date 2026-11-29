import numpy as np
from django.core.management.base import BaseCommand, CommandError

from gallery.models import GeneratedImage
from search.embedder import get_image_embedder, open_for_embedding


class Command(BaseCommand):
    help = "Re-embed some dataset images and compare with their Kaggle vectors (should be >= 0.99)."

    def add_arguments(self, parser):
        parser.add_argument("-n", type=int, default=32)

    def handle(self, *args, n, **opts):
        imgs = list(
            GeneratedImage.objects.filter(source="dataset", embedding__isnull=False)
            .select_related("embedding").order_by("?")[:n]
        )
        if not imgs:
            raise CommandError("No embedded dataset images found.")
        embedder = get_image_embedder()
        opened = []
        for img in imgs:
            try:
                opened.append((img, open_for_embedding(img)))
            except Exception as exc:
                self.stderr.write(f"#{img.id}: {exc}")
        if not opened:
            raise CommandError("Could not open any dataset images. Are the thumbnails in MEDIA_ROOT/dataset?")
        new = embedder.embed([im for _, im in opened])
        old = np.stack([np.asarray(img.embedding.vector, dtype=np.float32) for img, _ in opened])
        cos = np.sum(new * old, axis=1)
        msg = f"{len(cos)} images: min cosine {cos.min():.4f}, mean {cos.mean():.4f}"
        if cos.min() >= 0.99:
            self.stdout.write(self.style.SUCCESS(msg + " -> matches the Kaggle embeddings"))
        else:
            self.stdout.write(self.style.ERROR(msg + " -> does NOT match; check CLIP_MODEL_NAME and preprocessing"))
