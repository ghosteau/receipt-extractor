"""Shared test doubles and sample data."""

import io
import json
import threading
import time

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


class FakeBackend:
    """A Backend that returns scripted replies instead of running a model."""

    name = "fake"
    model = "fake-model"
    device = "cpu"

    def __init__(
        self,
        outputs: list[str] | None = None,
        *,
        delay: float = 0.0,
        load_delay: float = 0.0,
        load_error: Exception | None = None,
        generate_error: Exception | None = None,
    ) -> None:
        self.outputs = outputs if outputs is not None else [SAMPLE_OUTPUT]
        self.delay = delay
        self.load_delay = load_delay
        self.load_error = load_error
        self.generate_error = generate_error
        self.calls = 0
        self.deadlines: list[float | None] = []
        self.prompts: list[str] = []
        self.max_concurrent = 0
        self._running = 0
        self._counter_lock = threading.Lock()

    def load(self) -> None:
        time.sleep(self.load_delay)
        if self.load_error is not None:
            raise self.load_error

    def generate(self, image: Image.Image, prompt: str, *, deadline: float | None = None) -> str:
        with self._counter_lock:
            self.calls += 1
            self.deadlines.append(deadline)
            self.prompts.append(prompt)
            call = self.calls
            self._running += 1
            self.max_concurrent = max(self.max_concurrent, self._running)
        try:
            time.sleep(self.delay)
            if self.generate_error is not None:
                raise self.generate_error
            return self.outputs[min(call, len(self.outputs)) - 1]
        finally:
            with self._counter_lock:
                self._running -= 1
