"""The fallback chain: Cloudflare -> Pollinations -> AI Horde -> saved gallery."""

import logging
import random
import uuid
from dataclasses import dataclass, field

from django.conf import settings
from django.core.files.base import ContentFile
from django.db.models import F
from django.utils import timezone

from gallery.models import GeneratedImage
from gallery.thumbs import attach_thumbnail
from search.dispatch import request_embedding

from .models import DailyUsage
from .providers import PROVIDER_CHAIN, ProviderError, QuotaExhausted

log = logging.getLogger(__name__)


@dataclass
class ChainOutcome:
    image: GeneratedImage | None
    attempts: list[dict] = field(default_factory=list)  # what happened at each provider

    @property
    def ok(self):
        return self.image is not None


def _today():
    return timezone.now().astimezone(timezone.timezone.utc).date()


def _usage(provider_name):
    usage, _ = DailyUsage.objects.get_or_create(date=_today(), provider=provider_name)
    return usage


def provider_available(provider_name) -> bool:
    usage = _usage(provider_name)
    cap = settings.PROVIDER_DAILY_CAPS.get(provider_name)
    return not usage.exhausted and (cap is None or usage.count < cap)


def _record_success(provider_name):
    DailyUsage.objects.filter(date=_today(), provider=provider_name).update(count=F("count") + 1)


def _mark_exhausted(provider_name):
    DailyUsage.objects.filter(date=_today(), provider=provider_name).update(exhausted=True)


def generate_image(prompt: str, width: int = 1024, height: int = 1024, only: str | None = None) -> ChainOutcome:
    prompt = prompt.strip()[: settings.MAX_PROMPT_LENGTH]
    seed = random.randint(1, 2**31 - 1)
    outcome = ChainOutcome(image=None)

    for cls in PROVIDER_CHAIN:
        provider = cls()
        if only and provider.name != only:
            continue
        if not provider.is_configured():
            outcome.attempts.append({"provider": provider.name, "status": "not_configured"})
            continue
        if not provider_available(provider.name):
            outcome.attempts.append({"provider": provider.name, "status": "daily_cap_reached"})
            continue
        try:
            result = provider.generate(prompt, width, height, seed)
        except QuotaExhausted as exc:
            _mark_exhausted(provider.name)
            log.warning("%s quota exhausted: %s", provider.name, exc)
            outcome.attempts.append({"provider": provider.name, "status": "quota_exhausted"})
            continue
        except ProviderError as exc:
            log.warning("%s failed: %s", provider.name, exc)
            outcome.attempts.append({"provider": provider.name, "status": "error", "detail": str(exc)[:200]})
            continue

        _record_success(provider.name)
        image = GeneratedImage(
            prompt=prompt,
            provider=result.provider,
            model_name=result.model_name,
            seed=result.seed,
            width=result.width,
            height=result.height,
        )
        try:
            image.image.save(f"{uuid.uuid4().hex}.{result.extension}", ContentFile(result.image_bytes), save=False)
        except Exception as exc:  # storage (Hugging Face) unreachable: report it instead of crashing
            log.error("could not store image from %s: %s", provider.name, exc)
            outcome.attempts.append({"provider": provider.name, "status": "storage_error", "detail": str(exc)[:200]})
            return outcome
        try:
            attach_thumbnail(image, result.image_bytes)
        except Exception as exc:  # a bad thumbnail must not lose the image
            log.warning("thumbnail failed: %s", exc)
        image.save()
        request_embedding()  # no-op unless the GitHub workflow is configured (Phase 6)
        outcome.attempts.append({"provider": provider.name, "status": "ok"})
        outcome.image = image
        return outcome

    return outcome


def fallback_samples(limit=8):
    """Last resort: show images we already have."""
    return list(GeneratedImage.objects.all()[:limit])
