import time

from django.core.management.base import BaseCommand
from django.db import connection

from search import services
from search.encoder import get_encoder


class Command(BaseCommand):
    help = 'Search from the terminal: python manage.py search_index "a castle at sunset"'

    def add_arguments(self, parser):
        parser.add_argument("query")
        parser.add_argument("-k", type=int, default=8)

    def handle(self, *args, query, k, **opts):
        t0 = time.perf_counter()
        get_encoder()  # load the model first so the timings below are per query
        t1 = time.perf_counter()
        vec = services.query_vector(query)
        t2 = time.perf_counter()
        from search.backends import nearest

        hits = nearest(vec, limit=k)
        t3 = time.perf_counter()
        for (img, score) in services._hydrate(hits):
            self.stdout.write(f"{score:.3f}  #{img.id:<6} {img.prompt[:100]}")
        self.stdout.write(self.style.SUCCESS(
            f"backend {connection.vendor}: model load {(t1 - t0) * 1000:.0f} ms, "
            f"encode {(t2 - t1) * 1000:.0f} ms, search {(t3 - t2) * 1000:.0f} ms"
        ))
