import time

from django.core.management.base import BaseCommand
from django.db.models import Q

from gallery.models import GeneratedImage
from search.embedder import get_image_embedder, open_for_embedding
from search.models import ImageEmbedding


class Command(BaseCommand):
    help = "Embed images that have no CLIP vector yet (new generations). Needs requirements-embed.txt."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=None, help="stop after N images")
        parser.add_argument("--batch", type=int, default=16)
        parser.add_argument("--retry-failed", action="store_true", help="also retry images that failed before")
        parser.add_argument("--loop", action="store_true", help="keep running and check every --interval seconds")
        parser.add_argument("--interval", type=int, default=30)

    def pending(self, retry_failed):
        qs = GeneratedImage.objects.filter(embedding__isnull=True).exclude(Q(image="") & Q(thumb=""))
        if not retry_failed:
            qs = qs.filter(embed_error="")
        return qs.order_by("id")

    def handle(self, *args, limit, batch, retry_failed, loop, interval, **opts):
        embedder = None
        while True:
            todo = list(self.pending(retry_failed)[:limit] if limit else self.pending(retry_failed))
            if todo:
                if embedder is None:
                    t = time.time()
                    embedder = get_image_embedder()
                    self.stdout.write(f"Loaded CLIP on {embedder.device} in {time.time() - t:.1f}s")
                ok, failed = self.embed_all(embedder, todo, batch)
                self.stdout.write(self.style.SUCCESS(f"Embedded {ok}, failed {failed}."))
            elif not loop:
                self.stdout.write("Nothing to embed.")
            if not loop:
                return
            retry_failed = False  # only retry once per run
            time.sleep(interval)

    def embed_all(self, embedder, todo, batch):
        ok = failed = 0
        for start in range(0, len(todo), batch):
            chunk, images = [], []
            for img in todo[start:start + batch]:
                try:
                    images.append(open_for_embedding(img))
                    chunk.append(img)
                except Exception as exc:
                    GeneratedImage.objects.filter(pk=img.pk).update(embed_error=f"open: {exc}"[:255])
                    self.stderr.write(f"  #{img.id}: cannot open image: {exc}")
                    failed += 1
            if not chunk:
                continue
            vectors = embedder.embed(images)
            ImageEmbedding.objects.bulk_create(
                [ImageEmbedding(image_id=img.id, vector=v) for img, v in zip(chunk, vectors)],
                ignore_conflicts=True,
            )
            GeneratedImage.objects.filter(pk__in=[i.id for i in chunk]).update(embed_error="")
            ok += len(chunk)
            self.stdout.write(f"  {ok + failed}/{len(todo)}")
        return ok, failed
