"""Opens uploaded receipt photos: JPEG, PNG, WebP and iPhone HEIC."""

import io
import math

import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

MAX_PIXELS = 8_000_000
# Pillow calls a phone JPEG that carries a second image (HDR gain map, portrait depth) "MPO".
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "HEIF"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/heic",
    "image/heif",
    "application/octet-stream",
}


class UnsupportedImageType(Exception):
    """The upload is not a JPEG, PNG, WebP or HEIC image."""


class UnreadableImage(Exception):
    """The upload claims to be an image but can't be decoded."""


def load_image(data: bytes, content_type: str | None = None) -> Image.Image:
    if content_type is not None and content_type.split(";")[0].strip().lower() not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedImageType(content_type)
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:
        raise UnreadableImage(str(exc)) from exc
    if image.format not in ALLOWED_FORMATS:
        raise UnsupportedImageType(image.format or "unknown")

    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if width * height > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (width * height))
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS
        )
    return image
