"""Runs one receipt photo through a backend and returns checked receipt data."""

import threading
import time

from PIL import Image

from receipt_extractor.backends.base import Backend
from receipt_extractor.parsing import ParseError, parse_receipt
from receipt_extractor.prompt import EXTRACTION_PROMPT, RETRY_PROMPT
from receipt_extractor.schema import Receipt
from receipt_extractor.validation import check_math


class ExtractionError(Exception):
    """The model answered, but never with usable receipt data."""


class ExtractorBusy(Exception):
    """Another receipt was still being read when this one's time ran out."""


class Extractor:
    """Turns receipt photos into `Receipt` data, one at a time.

    Safe to share between threads. Only one photo is ever in the model at once,
    because two at the same time could run a GPU out of memory; the others wait.

    Args:
        backend: What runs the model. It must already be loaded.
        max_attempts: How many times to ask before giving up on an unreadable reply.
    """

    def __init__(self, backend: Backend, max_attempts: int = 2) -> None:
        self.backend = backend
        self.max_attempts = max_attempts
        self._lock = threading.Lock()

    def extract(self, image: Image.Image, deadline: float | None = None) -> Receipt:
        """Read one receipt photo.

        Args:
            image: The photo, as returned by `receipt_extractor.images.load_image`.
            deadline: When to give up, on the `time.monotonic()` clock. None means no limit.
                It covers waiting for other receipts as well as reading this one.

        Returns:
            The receipt. Fields the model couldn't read are None, and `warnings` lists
            anything worth checking by hand.

        Raises:
            ExtractorBusy: The deadline passed while waiting for another receipt.
            ExtractionError: The model never replied with usable receipt data.
            ReplyCutOff: The model's reply hit its length limit.
            ReplyStuck: The model kept repeating itself, usually over a sideways or blurry photo.
            BackendUnavailable: The model can't be reached or can't answer.
        """
        for attempt in range(self.max_attempts):
            reply = self._ask(image, RETRY_PROMPT if attempt else EXTRACTION_PROMPT, deadline)
            try:
                receipt = parse_receipt(reply)
            except ParseError:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                continue
            receipt.warnings = receipt.warnings + check_math(receipt)
            return receipt
        raise ExtractionError("The model didn't return receipt data.")

    def _ask(self, image: Image.Image, prompt: str, deadline: float | None) -> str:
        """Wait for the model to be free, then ask it."""
        # Lock.acquire treats -1 as "wait forever".
        wait = -1 if deadline is None else max(0.0, deadline - time.monotonic())
        if not self._lock.acquire(timeout=wait):
            raise ExtractorBusy("Still reading another receipt.")
        try:
            return self.backend.generate(image, prompt, deadline=deadline)
        finally:
            self._lock.release()
