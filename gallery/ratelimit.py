"""Fixed-window rate limits stored in Django's cache.

The site runs one gunicorn process, so the default in-memory cache is shared by all its threads.
Per-IP limits keep one visitor from hogging the site; the global generation cap protects the free
provider quotas no matter how many IPs are involved.
"""

import time
from functools import wraps

from django.conf import settings
from django.core.cache import cache
from django.http import JsonResponse
from django.shortcuts import render


def client_ip(request) -> str:
    # Cloudflare sits in front of Render and sets these; clients cannot spoof them.
    # X-Forwarded-For is NOT used: Render appends to whatever the client sent.
    meta = request.META
    return (meta.get("HTTP_TRUE_CLIENT_IP") or meta.get("HTTP_CF_CONNECTING_IP")
            or meta.get("REMOTE_ADDR") or "unknown").strip()


def hit(key: str, limit: int, window: int) -> tuple[bool, int]:
    """Count one request. Returns (allowed, seconds until the window resets)."""
    now = int(time.time())
    start = now - now % window
    bucket = f"rl:{key}:{start}"
    cache.add(bucket, 0, timeout=window + 5)
    try:
        count = cache.incr(bucket)
    except ValueError:  # expired between add and incr
        cache.set(bucket, 1, timeout=window + 5)
        count = 1
    return count <= limit, start + window - now


def check(request, scope: str) -> int | None:
    """Apply every limit configured for `scope`. Returns retry-after seconds if blocked, else None."""
    ip = client_ip(request)
    for limit, window, per in settings.RATE_LIMITS.get(scope, []):
        key = f"{scope}:{window}:{ip if per == 'ip' else 'all'}"
        allowed, retry_after = hit(key, limit, window)
        if not allowed:
            return retry_after
    return None


def _wait_text(seconds: int) -> str:
    if seconds < 90:
        return f"{seconds} seconds"
    if seconds < 5400:
        return f"{round(seconds / 60)} minutes"
    return f"{round(seconds / 3600)} hours"


def limited_response(request, retry_after: int, kind: str = "html"):
    message = f"You're going a bit fast. Please try again in {_wait_text(retry_after)}."
    if kind == "json":
        resp = JsonResponse({"error": message, "retry_after": retry_after}, status=429)
    elif request.headers.get("HX-Request"):
        resp = render(request, "_notice.html", {"message": message, "tone": "warn"}, status=429)
    else:
        resp = render(request, "429.html", {"message": message}, status=429)
    resp["Retry-After"] = str(retry_after)
    return resp


def rate_limit(scope: str, kind: str = "html", methods: tuple = ("GET", "POST")):
    def decorator(view):
        @wraps(view)
        def wrapped(request, *args, **kwargs):
            if request.method in methods:
                retry_after = check(request, scope)
                if retry_after is not None:
                    return limited_response(request, retry_after, kind)
            return view(request, *args, **kwargs)
        return wrapped
    return decorator
