from .base import GenerationResult, ImageProvider, ProviderError, QuotaExhausted
from .cloudflare import CloudflareProvider
from .horde import HordeProvider
from .pollinations import PollinationsProvider

# Order matters: fastest/best first, slowest last.
PROVIDER_CHAIN = [CloudflareProvider, PollinationsProvider, HordeProvider]
PROVIDERS = {cls.name: cls for cls in PROVIDER_CHAIN}

__all__ = [
    "GenerationResult", "ImageProvider", "ProviderError", "QuotaExhausted",
    "PROVIDER_CHAIN", "PROVIDERS",
]
