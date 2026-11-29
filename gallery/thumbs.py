import io
import uuid

from django.core.files.base import ContentFile
from PIL import Image

THUMB_SIDE = 512


def make_thumbnail(image_bytes: bytes):
    """Return (ContentFile, width, height) for a 512px WebP thumbnail."""
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    full_w, full_h = im.size
    im.thumbnail((THUMB_SIDE, THUMB_SIDE))
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=80, method=4)
    return ContentFile(buf.getvalue(), name=f"{uuid.uuid4().hex}.webp"), full_w, full_h


def attach_thumbnail(img, image_bytes: bytes):
    thumb, w, h = make_thumbnail(image_bytes)
    img.thumb.save(thumb.name, thumb, save=False)
    img.width, img.height = w, h  # real pixel size, whatever the provider returned
