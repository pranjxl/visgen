"""Small boto3 helpers for Cloudflare R2 (S3-compatible)."""

import mimetypes

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

CONTENT_TYPES = {".webp": "image/webp", ".onnx": "application/octet-stream", ".json": "application/json"}
IMMUTABLE = "public, max-age=31536000, immutable"


def client():
    import boto3
    from botocore.config import Config

    if not settings.R2_BUCKET:
        raise ImproperlyConfigured("Set R2_BUCKET, R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY first.")
    return boto3.client(
        "s3",
        endpoint_url=settings.R2_ENDPOINT_URL,
        aws_access_key_id=settings.R2_ACCESS_KEY_ID,
        aws_secret_access_key=settings.R2_SECRET_ACCESS_KEY,
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 5, "mode": "adaptive"},
                      max_pool_connections=32),
    )


def content_type(name: str) -> str:
    for ext, ctype in CONTENT_TYPES.items():
        if name.lower().endswith(ext):
            return ctype
    return mimetypes.guess_type(name)[0] or "application/octet-stream"


def existing_keys(s3, prefix: str = "") -> set[str]:
    keys = set()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=settings.R2_BUCKET, Prefix=prefix):
        keys.update(obj["Key"] for obj in page.get("Contents", []))
    return keys
