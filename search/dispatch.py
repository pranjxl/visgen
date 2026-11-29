"""Ask GitHub Actions to embed new images right after they are generated (optional)."""

import logging
import threading
import time

import requests
from django.conf import settings

log = logging.getLogger(__name__)
_last = {"t": 0.0}
_lock = threading.Lock()
MIN_INTERVAL = 60  # seconds; one queued run picks up everything generated meanwhile


def _send():
    try:
        r = requests.post(
            f"https://api.github.com/repos/{settings.GITHUB_DISPATCH_REPO}/dispatches",
            json={"event_type": "embed-images"},
            headers={
                "Authorization": f"Bearer {settings.GITHUB_DISPATCH_TOKEN}",
                "Accept": "application/vnd.github+json",
            },
            timeout=10,
        )
        if r.status_code != 204:
            log.warning("embed dispatch failed: %s %s", r.status_code, r.text[:200])
    except requests.RequestException as exc:
        log.warning("embed dispatch error: %s", exc)


def request_embedding(background: bool = True) -> bool:
    """Returns True if a dispatch was sent. Never raises and never blocks the request."""
    if not (settings.GITHUB_DISPATCH_REPO and settings.GITHUB_DISPATCH_TOKEN):
        return False
    with _lock:
        now = time.monotonic()
        if now - _last["t"] < MIN_INTERVAL:
            return False
        _last["t"] = now
    if background:
        threading.Thread(target=_send, daemon=True).start()
    else:
        _send()
    return True
