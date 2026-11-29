"""Shared Hugging Face helpers for the upload commands."""

from django.conf import settings
from django.core.management.base import CommandError


def api_and_repo():
    from huggingface_hub import HfApi

    if not settings.HF_REPO_ID:
        raise CommandError("Set HF_REPO_ID (e.g. yourname/visgen-images) in .env first.")
    if not settings.HF_TOKEN:
        raise CommandError("Set HF_TOKEN (a Hugging Face token with write access) in .env first.")
    api = HfApi(token=settings.HF_TOKEN)
    api.create_repo(settings.HF_REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    return api, settings.HF_REPO_ID
