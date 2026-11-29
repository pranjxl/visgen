"""CLIP image embeddings for new images. Uses PyTorch, so it runs in a separate job
(your PC or GitHub Actions), never in the 512 MB web process.

Matches the Kaggle build: same model, same processor, eager attention, L2-normalised,
computed from the 512px WebP thumbnail when one exists.
"""

from functools import lru_cache

import numpy as np
from django.conf import settings


class ImageEmbedder:
    def __init__(self, model_name: str, device: str | None = None):
        import torch
        from transformers import CLIPImageProcessor, CLIPModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name, attn_implementation="eager").to(self.device).eval()
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.dim = self.model.config.projection_dim

    def embed(self, images) -> np.ndarray:
        """PIL images -> (n, dim) float32, L2-normalised."""
        torch = self.torch
        inputs = self.processor(images=[im.convert("RGB") for im in images], return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):  # newer transformers may return an output object
            feats = feats.image_embeds if getattr(feats, "image_embeds", None) is not None else feats.pooler_output
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)


@lru_cache(maxsize=1)
def get_image_embedder() -> ImageEmbedder:
    return ImageEmbedder(settings.CLIP_MODEL_NAME)


def open_for_embedding(img):
    """Open the same file the dataset was embedded from: the thumbnail if present."""
    from PIL import Image

    field = img.thumb if img.thumb else img.image
    with field.open("rb") as fh:
        im = Image.open(fh)
        im.load()
    return im
