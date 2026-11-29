import base64

import requests
from django.conf import settings

from .base import GenerationResult, ImageProvider, ProviderError, QuotaExhausted

API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"


class CloudflareProvider(ImageProvider):
    """Cloudflare Workers AI, FLUX.1 schnell. Free: 10,000 neurons per UTC day."""

    name = "cloudflare"

    def is_configured(self):
        return bool(settings.CLOUDFLARE_ACCOUNT_ID and settings.CLOUDFLARE_API_TOKEN)

    def generate(self, prompt, width, height, seed):
        url = API.format(account=settings.CLOUDFLARE_ACCOUNT_ID, model=settings.CLOUDFLARE_MODEL)
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}"},
                # FLUX schnell on Workers AI rejects "seed" (400), so it is not sent.
                json={"prompt": prompt[:2048], "steps": 4},
                timeout=60,
            )
        except requests.RequestException as exc:
            raise ProviderError(f"cloudflare network error: {exc}") from exc

        if resp.status_code == 429 or ("neuron" in resp.text.lower() and resp.status_code >= 400):
            raise QuotaExhausted(f"cloudflare quota: {resp.status_code} {resp.text[:200]}")
        if resp.status_code != 200:
            raise ProviderError(f"cloudflare {resp.status_code}: {resp.text[:200]}")

        data = resp.json()
        image_b64 = (data.get("result") or {}).get("image") or data.get("image")
        if not image_b64:
            raise ProviderError(f"cloudflare returned no image: {str(data)[:200]}")
        # FLUX schnell on Workers AI returns a 1024x1024 JPEG by default.
        return GenerationResult(
            image_bytes=base64.b64decode(image_b64),
            provider=self.name,
            model_name=settings.CLOUDFLARE_MODEL,
            seed=None,  # Cloudflare picks its own seed and does not return it
        )
