"""Runs one receipt photo through a backend and returns checked receipt data."""

import threading
import time

from PIL import Image

from receipt_extractor.backends.base import Backend, DeadlineExceeded, ReplyCutOff
from receipt_extractor.framing import frame
from receipt_extractor.parsing import ParseError, parse_receipt
from receipt_extractor.prompt import EXTRACTION_PROMPT, RETRY_PROMPT, WHICH_WAY_UP_PROMPT
from receipt_extractor.schema import Receipt
from receipt_extractor.validation import check_math


# One word takes a second or two. A model that needs longer than this is rambling.
QUESTION_LIMIT_S = 30.0
SIDEWAYS_WARNING = "The photo looks sideways, so this may be wrong. Turn it upright and try again."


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
        auto_crop: Crop each photo to the receipt, and turn a sideways one upright, before reading it.
    """

    def __init__(self, backend: Backend, max_attempts: int = 2, auto_crop: bool = True) -> None:
        self.backend = backend
        self.max_attempts = max_attempts
        self.auto_crop = auto_crop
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
        warnings: list[str] = []
        if self.auto_crop:
            image, sideways = frame(image)
            if sideways:
                upright = self._turn_upright(image, deadline)
                if upright is None:
                    warnings.append(SIDEWAYS_WARNING)
                else:
                    image = upright

        for attempt in range(self.max_attempts):
            reply = self._ask(image, RETRY_PROMPT if attempt else EXTRACTION_PROMPT, deadline)
            try:
                receipt = parse_receipt(reply)
            except ParseError:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                continue
            receipt.warnings = warnings + receipt.warnings + check_math(receipt)
            return receipt
        raise ExtractionError("The model didn't return receipt data.")

    def _turn_upright(self, image: Image.Image, deadline: float | None) -> Image.Image | None:
        """Turn a sideways receipt upright, or return None if the model can't tell which way that is.

        Gemma 4 reliably recognizes upright print, but not how far other print is turned, and a
        small model may recognize neither. So each way is tried, and only a single clear winner counts.
        """
        upright = []
        for turn in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
            turned = image.transpose(turn)
            try:
                answer = self._ask(turned, WHICH_WAY_UP_PROMPT, deadline, limit=QUESTION_LIMIT_S)
            except (ReplyCutOff, DeadlineExceeded):
                if deadline is not None and time.monotonic() >= deadline:
                    raise
                continue
            if answer.strip().strip(".").lower() == "top":
                upright.append(turned)
        return upright[0] if len(upright) == 1 else None

    def _ask(self, image: Image.Image, prompt: str, deadline: float | None, limit: float | None = None) -> str:
        """Wait for the model to be free, then ask it. `limit` is the most seconds the answer itself may take."""
        # Lock.acquire treats -1 as "wait forever".
        wait = -1 if deadline is None else max(0.0, deadline - time.monotonic())
        if not self._lock.acquire(timeout=wait):
            raise ExtractorBusy("Still reading another receipt.")
        try:
            if limit is not None:
                limited = time.monotonic() + limit
                deadline = limited if deadline is None else min(deadline, limited)
            return self.backend.generate(image, prompt, deadline=deadline)
        finally:
            self._lock.release()
