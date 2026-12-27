"""Shared test doubles and sample data."""

import io
import json
import threading
import time

from PIL import Image, ImageDraw


def image_bytes(fmt: str = "PNG", size: tuple[int, int] = (50, 50), **save_kwargs) -> bytes:
    """Encode a plain image in the given format, the way a phone or browser would upload it."""
    if fmt == "HEIF":
        import pillow_heif

        pillow_heif.register_heif_opener()
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()


DARK = (60, 50, 45)
PAPER = (240, 240, 238)


def receipt(size=(400, 1000)) -> Image.Image:
    """White paper with rows of dark marks, like a printed receipt."""
    paper = Image.new("RGB", size, PAPER)
    draw = ImageDraw.Draw(paper)
    for y in range(40, size[1] - 40, 30):
        for x in range(30, size[0] - 130, 14):
            draw.rectangle((x, y, x + 8, y + 14), fill=(30, 30, 30))
        draw.rectangle((size[0] - 90, y, size[0] - 30, y + 14), fill=(30, 30, 30))
    return paper


def photo(paper: Image.Image, at=(500, 300), size=(1500, 1600), background=DARK, tilt=0) -> tuple[Image.Image, tuple]:
    """Put the paper on a table. Returns the photo and the box the paper really takes up."""
    scene = Image.new("RGB", size, background)
    mask = Image.new("L", paper.size, 255).rotate(tilt, expand=True)
    paper = paper.rotate(tilt, expand=True)
    scene.paste(paper, at, mask)
    return scene, (at[0], at[1], at[0] + paper.width, at[1] + paper.height)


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
        self.images: list[Image.Image] = []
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
            self.images.append(image)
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
