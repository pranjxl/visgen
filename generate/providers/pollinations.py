from urllib.parse import quote

import requests
from django.conf import settings

from .base import GenerationResult, ImageProvider, ProviderError, QuotaExhausted

LEGACY_URL = "https://image.pollinations.ai/prompt/{prompt}"  # anonymous, ~1 request / 15 s
KEYED_URL = "https://gen.pollinations.ai/image/{prompt}"      # needs a key from enter.pollinations.ai


class PollinationsProvider(ImageProvider):
    name = "pollinations"

    def generate(self, prompt, width, height, seed):
        key = settings.POLLINATIONS_API_KEY
        url = (KEYED_URL if key else LEGACY_URL).format(prompt=quote(prompt[:1000], safe=""))
        params = {"width": width, "height": height, "seed": seed, "model": "flux", "nologo": "true"}
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=90)
        except requests.RequestException as exc:
            raise ProviderError(f"pollinations network error: {exc}") from exc

        if resp.status_code == 429:
            raise ProviderError("pollinations rate limited")  # short-term, not a daily quota
        if resp.status_code in (401, 402, 403):
            raise QuotaExhausted(f"pollinations {resp.status_code}: {resp.text[:200]}")
        ctype = resp.headers.get("content-type", "")
        if resp.status_code != 200 or not ctype.startswith("image/"):
            raise ProviderError(f"pollinations {resp.status_code} ({ctype}): {resp.text[:200]}")

        return GenerationResult(
            image_bytes=resp.content,
            provider=self.name,
            model_name="pollinations/flux",
            seed=seed,
            width=width,
            height=height,
            extension="png" if "png" in ctype else "jpg",
        )
