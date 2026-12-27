"""Opens uploaded receipt photos: JPEG, PNG, WebP and iPhone HEIC."""

import io
import math

import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

# A cap on total pixels, not on the longest side, so a long, narrow receipt keeps its detail.
MAX_PIXELS = 8_000_000
# Pillow calls a phone JPEG that carries a second image (HDR gain map, portrait depth) "MPO".
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "HEIF"}


class UnsupportedImageType(Exception):
    """The upload is not a JPEG, PNG, WebP or HEIC image."""


class UnreadableImage(Exception):
    """The upload looks like an image but can't be opened."""


def _claims_not_to_be_an_image(content_type: str | None) -> bool:
    declared = (content_type or "").split(";")[0].strip().lower()
    # Phones and browsers often send HEIC with no type, or a generic one.
    return declared not in ("", "application/octet-stream") and not declared.startswith("image/")


def load_image(data: bytes, content_type: str | None = None) -> Image.Image:
    """Open a receipt photo and get it ready for a model.

    The result is upright (phones store rotation as a note, not in the pixels), RGB, on a
    white background, and no larger than MAX_PIXELS.

    Args:
        data: The file's bytes.
        content_type: The type the uploader claimed, if any. Only used to turn away files that
            say they aren't images; what counts is what the bytes turn out to be.

    Raises:
        UnsupportedImageType: It isn't a JPEG, PNG, WebP or HEIC image.
        UnreadableImage: It can't be opened, for example because it's damaged.
    """
    if _claims_not_to_be_an_image(content_type):
        raise UnsupportedImageType(content_type)
    try:
        opened = Image.open(io.BytesIO(data))
        # Before decoding, because Pillow hands some other formats to outside programs.
        if opened.format not in ALLOWED_FORMATS:
            raise UnsupportedImageType(opened.format or "unknown")
        opened.load()
    except UnsupportedImageType:
        raise
    except Exception as exc:
        raise UnreadableImage(str(exc)) from exc

    image: Image.Image = ImageOps.exif_transpose(opened)
    if image.has_transparency_data:
        # Converting straight to RGB would turn a clear background black and hide black text.
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = image.convert("RGB")

    width, height = image.size
    if width * height > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (width * height))
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS)
    return image
