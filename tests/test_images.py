import io

import pytest
from PIL import Image

from receipt_extractor.images import MAX_PIXELS, UnreadableImage, UnsupportedImageType, load_image
from tests.fakes import image_bytes


def test_png_jpeg_and_webp_load_as_rgb():
    for fmt in ("PNG", "JPEG", "WEBP"):
        assert load_image(image_bytes(fmt)).mode == "RGB"


def test_exif_rotation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6
    assert load_image(image_bytes("JPEG", (400, 200), exif=exif)).size == (200, 400)


def test_heic_loads():
    try:
        data = image_bytes("HEIF")
    except Exception:
        pytest.skip("HEIF encoder not available in this environment")
    assert load_image(data, "image/heic").mode == "RGB"


def test_octet_stream_content_type_is_accepted():
    assert load_image(image_bytes("PNG"), "application/octet-stream").size == (50, 50)


def test_unsupported_content_type_rejected():
    with pytest.raises(UnsupportedImageType):
        load_image(image_bytes("PNG"), "application/pdf")


def test_unsupported_format_rejected():
    with pytest.raises(UnsupportedImageType):
        load_image(image_bytes("GIF"))


def test_other_formats_are_refused_before_they_are_decoded():
    """Pillow decodes PostScript by running Ghostscript, which an upload from a stranger must never reach."""
    postscript = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n%%EndComments\nshowpage\n"
    with pytest.raises(UnsupportedImageType):
        load_image(postscript, "image/jpeg")


def test_garbage_bytes_unreadable():
    with pytest.raises(UnreadableImage):
        load_image(b"not an image", "image/jpeg")


def test_tall_receipt_keeps_full_resolution():
    assert load_image(image_bytes("PNG", (1000, 6000))).size == (1000, 6000)


def test_huge_photo_downscaled_to_pixel_cap():
    w, h = load_image(image_bytes("PNG", (4000, 4000))).size
    assert w == h and w * h <= MAX_PIXELS


def test_phone_jpeg_with_embedded_second_image_loads():
    first, second = Image.new("RGB", (60, 40), "white"), Image.new("RGB", (30, 20), "black")
    buffer = io.BytesIO()
    first.save(buffer, format="MPO", save_all=True, append_images=[second])
    image = load_image(buffer.getvalue(), "image/jpeg")
    assert image.mode == "RGB" and image.size == (60, 40)


def test_odd_image_content_types_are_accepted_when_the_bytes_are_fine():
    for content_type in ("image/jpg", "image/pjpeg", "image/heic-sequence", "", "IMAGE/JPEG; charset=binary"):
        assert load_image(image_bytes("JPEG"), content_type).size == (50, 50)


def test_transparent_background_becomes_white():
    buffer = io.BytesIO()
    Image.new("RGBA", (20, 20), (0, 0, 0, 0)).save(buffer, format="PNG")
    assert load_image(buffer.getvalue()).getpixel((5, 5)) == (255, 255, 255)
