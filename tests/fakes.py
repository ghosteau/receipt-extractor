"""Shared test doubles and sample data."""

import io
import json

from PIL import Image


def image_bytes(fmt: str = "PNG", size: tuple[int, int] = (50, 50), **save_kwargs) -> bytes:
    """Encode a plain image in the given format, the way a phone or browser would upload it."""
    if fmt == "HEIF":
        import pillow_heif

        pillow_heif.register_heif_opener()
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()

SAMPLE_OUTPUT = json.dumps(
    {
        "merchant": {"name": "Fresh Mart", "address": "123 Main St, Columbus, OH", "phone": None},
        "purchased_at": "2026-12-13T14:32:00",
        "currency": "USD",
        "items": [
            {
                "description": "WHOLE MILK 1GAL",
                "quantity": 1,
                "unit_price": "3.49",
                "total": "3.49",
                "category": "dairy",
            },
            {
                "description": "SAVINGS",
                "quantity": None,
                "unit_price": None,
                "total": "-0.50",
                "category": "discount",
            },
        ],
        "subtotal": "2.99",
        "tax": "0.18",
        "total": "3.17",
        "payment": {"method": "card", "card_last4": "4821"},
    },
    indent=2,
)
