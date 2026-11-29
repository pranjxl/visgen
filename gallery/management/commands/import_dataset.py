import shutil
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from gallery.models import GeneratedImage


class Command(BaseCommand):
    help = "Load the Phase 2 index (metadata + thumbnails) into the database and media folder."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=None, help="import only the first N rows")
        parser.add_argument("--no-copy", action="store_true", help="skip copying thumbnails into MEDIA_ROOT")

    def handle(self, *args, limit=None, no_copy=False, **opts):
        import pandas as pd

        index_dir = Path(settings.VISGEN_INDEX_DIR)
        meta = index_dir / "metadata.parquet"
        if not meta.exists():
            raise CommandError(f"{meta} not found. Unzip visgen_index.zip into {index_dir}.")
        df = pd.read_parquet(meta)
        if limit:
            df = df.head(limit)

        media_dir = Path(settings.MEDIA_ROOT) / "dataset"
        media_dir.mkdir(parents=True, exist_ok=True)
        existing = set(GeneratedImage.objects.filter(source="dataset").values_list("external_id", flat=True))

        new = []
        for row, r in df.iterrows():
            if r.image_name in existing:
                continue
            name = Path(r.file).name
            if not no_copy:
                src = index_dir / r.file
                if not src.exists():
                    continue
                shutil.copyfile(src, media_dir / name)
            new.append(GeneratedImage(
                prompt=r.prompt,
                provider="diffusiondb",
                model_name="stable-diffusion-v1",
                seed=int(r.seed),
                width=int(r.thumb_w),
                height=int(r.thumb_h),
                image=f"dataset/{name}",
                source=GeneratedImage.SOURCE_DATASET,
                external_id=r.image_name,
                index_row=int(row),
            ))

        with transaction.atomic():
            GeneratedImage.objects.bulk_create(new, batch_size=1000)
        self.stdout.write(self.style.SUCCESS(f"Imported {len(new):,} images ({len(existing):,} already present)."))
