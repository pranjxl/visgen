from django.core.management.base import BaseCommand

from gallery.models import GeneratedImage
from search.encoder import get_encoder
from search.index import top_k


class Command(BaseCommand):
    help = 'Search the Phase 2 index from the terminal: python manage.py search_index "a castle at sunset"'

    def add_arguments(self, parser):
        parser.add_argument("query")
        parser.add_argument("-k", type=int, default=8)

    def handle(self, *args, query, k, **opts):
        import time

        t = time.perf_counter()
        vec = get_encoder().encode(query)
        t_enc = time.perf_counter() - t
        hits = top_k(vec, k)
        t_all = time.perf_counter() - t
        by_row = {
            img.index_row: img
            for img in GeneratedImage.objects.filter(index_row__in=[i for i, _ in hits])
        }
        for row, score in hits:
            img = by_row.get(row)
            label = img.prompt[:100] if img else "(row not imported, run import_dataset)"
            self.stdout.write(f"{score:.3f}  #{row:<6} {label}")
        self.stdout.write(self.style.SUCCESS(f"encode {t_enc * 1000:.0f} ms, total {t_all * 1000:.0f} ms"))
