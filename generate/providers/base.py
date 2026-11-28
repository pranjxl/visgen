from dataclasses import dataclass


@dataclass
class GenerationResult:
    image_bytes: bytes
    provider: str
    model_name: str
    seed: int | None = None
    width: int = 1024
    height: int = 1024
    extension: str = "jpg"


class ProviderError(Exception):
    """The provider failed this time; try the next one."""


class QuotaExhausted(ProviderError):
    """The provider's free quota is used up for today; skip it until reset."""


class ImageProvider:
    name = "base"

    def is_configured(self) -> bool:
        return True

    def generate(self, prompt: str, width: int, height: int, seed: int) -> GenerationResult:
        raise NotImplementedError
