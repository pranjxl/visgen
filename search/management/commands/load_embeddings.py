import time
from pathlib import Path

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from gallery.models import GeneratedImage
from search.models import ImageEmbedding


class Command(BaseCommand):
    help = "Copy embeddings.npy into the ImageEmbedding table (run after import_dataset)."

    def add_arguments(self, parser):
        parser.add_argument("--batch", type=int, default=500)

    def handle(self, *args, batch, **opts):
        path = Path(settings.VISGEN_INDEX_DIR) / "embeddings.npy"
        if not path.exists():
            raise CommandError(f"{path} not found")
        emb = np.load(path, mmap_mode="r")
        if emb.shape[1] != settings.EMBEDDING_DIM:
            raise CommandError(f"expected {settings.EMBEDDING_DIM}-dim vectors, got {emb.shape[1]}")

        done = set(ImageEmbedding.objects.values_list("image_id", flat=True))
        todo = [
            (row, image_id)
            for row, image_id in GeneratedImage.objects.filter(index_row__isnull=False)
            .values_list("index_row", "id").order_by("index_row")
            if image_id not in done
        ]
        if not todo:
            self.stdout.write("Nothing to load. Run import_dataset first if this is unexpected.")
            return

        # Building the HNSW index once at the end is far faster than updating it per row.
        rebuild = connection.vendor == "postgresql" and len(todo) >= 1000
        if rebuild:
            with connection.cursor() as cur:
                cur.execute("DROP INDEX IF EXISTS search_embedding_hnsw")
            self.stdout.write("Dropped HNSW index for the bulk load.")

        t = time.time()
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            objs = []
            for row, image_id in chunk:
                v = np.asarray(emb[row], dtype=np.float32)
                objs.append(ImageEmbedding(image_id=image_id, vector=v / np.linalg.norm(v)))
            ImageEmbedding.objects.bulk_create(objs, ignore_conflicts=True)
            self.stdout.write(f"  {min(start + batch, len(todo)):,}/{len(todo):,}")
        self.stdout.write(f"Inserted {len(todo):,} rows in {time.time() - t:.0f}s")

        if rebuild:
            t = time.time()
            with connection.cursor() as cur:
                cur.execute("SET maintenance_work_mem = '128MB'")
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS search_embedding_hnsw "
                    "ON search_imageembedding USING hnsw (vector vector_cosine_ops)"
                )
            self.stdout.write(f"Rebuilt HNSW index in {time.time() - t:.0f}s")
        self.stdout.write(self.style.SUCCESS(f"Loaded {len(todo):,} embeddings."))
