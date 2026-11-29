"""Gunicorn config for Render's free instance (512 MB RAM, 0.1 CPU)."""

import os
import threading

bind = f"0.0.0.0:{os.environ.get('PORT', '10000')}"
workers = 1                 # one process: the text encoder is loaded once (~200 MB)
worker_class = "gthread"
threads = 4                 # a slow AI Horde generation must not block searches
timeout = 180               # AI Horde can take up to AI_HORDE_MAX_WAIT_SECONDS (120 s)
graceful_timeout = 30
keepalive = 5
max_requests = 1000         # recycle the worker now and then to cap memory creep
max_requests_jitter = 100
accesslog = "-"
errorlog = "-"


def post_worker_init(worker):
    """Load the text encoder in the background so the first search is not slow."""

    def warm():
        try:
            from search.encoder import get_encoder

            get_encoder().encode("warm up")
            worker.log.info("text encoder loaded")
        except Exception as exc:  # never stop the worker over this
            worker.log.warning("text encoder warm-up failed: %s", exc)

    threading.Thread(target=warm, daemon=True).start()
