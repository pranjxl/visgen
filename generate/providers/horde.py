import base64
import time

import requests
from django.conf import settings

from .base import GenerationResult, ImageProvider, ProviderError

BASE = "https://aihorde.net/api/v2"
CLIENT_AGENT = "visgen:0.1:https://github.com/pranjxl"


class HordeProvider(ImageProvider):
    """AI Horde: volunteer GPUs. Free and reliable but can be slow for anonymous users."""

    name = "horde"
    poll_interval = 3

    def _headers(self):
        return {"apikey": settings.AI_HORDE_API_KEY, "Client-Agent": CLIENT_AGENT}

    def generate(self, prompt, width, height, seed):
        # Anonymous users get small images faster; 512 is the safe size.
        size = 512
        body = {
            "prompt": prompt[:1000],
            "params": {"width": size, "height": size, "steps": 25, "n": 1, "seed": str(seed)},
            "nsfw": False,
            "censor_nsfw": True,
            "r2": True,
        }
        try:
            resp = requests.post(f"{BASE}/generate/async", json=body, headers=self._headers(), timeout=30)
        except requests.RequestException as exc:
            raise ProviderError(f"horde network error: {exc}") from exc
        if resp.status_code not in (200, 202):
            raise ProviderError(f"horde {resp.status_code}: {resp.text[:200]}")
        job_id = resp.json().get("id")
        if not job_id:
            raise ProviderError("horde returned no job id")

        deadline = time.monotonic() + settings.AI_HORDE_MAX_WAIT_SECONDS
        try:
            while time.monotonic() < deadline:
                check = requests.get(f"{BASE}/generate/check/{job_id}", headers=self._headers(), timeout=15).json()
                if check.get("faulted") or check.get("is_possible") is False:
                    raise ProviderError("horde job faulted or impossible")
                if check.get("done"):
                    break
                time.sleep(self.poll_interval)
            else:
                requests.delete(f"{BASE}/generate/status/{job_id}", headers=self._headers(), timeout=10)
                raise ProviderError("horde timed out")

            status = requests.get(f"{BASE}/generate/status/{job_id}", headers=self._headers(), timeout=30).json()
            gens = status.get("generations") or []
            if not gens:
                raise ProviderError("horde finished with no image")
            gen = gens[0]
            img = gen.get("img", "")
            if img.startswith("http"):
                image_bytes = requests.get(img, timeout=30).content
            else:
                image_bytes = base64.b64decode(img)
        except requests.RequestException as exc:
            raise ProviderError(f"horde network error: {exc}") from exc

        return GenerationResult(
            image_bytes=image_bytes,
            provider=self.name,
            model_name=gen.get("model", "horde"),
            seed=int(gen["seed"]) if str(gen.get("seed", "")).isdigit() else seed,
            width=size,
            height=size,
            extension="webp",
        )
