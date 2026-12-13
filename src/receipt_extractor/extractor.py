"""Runs one receipt photo through a backend and returns checked receipt data."""

import threading

from PIL import Image

from receipt_extractor.backends.base import Backend
from receipt_extractor.parsing import ParseError, parse_receipt
from receipt_extractor.prompt import EXTRACTION_PROMPT
from receipt_extractor.schema import Receipt
from receipt_extractor.validation import check_math


class ExtractionError(Exception):
    """The model never returned usable receipt data."""


class Extractor:
    def __init__(self, backend: Backend, max_attempts: int = 2) -> None:
        self.backend = backend
        self.max_attempts = max_attempts
        self._lock = threading.Lock()

    def extract(self, image: Image.Image) -> Receipt:
        for _ in range(self.max_attempts):
            with self._lock:
                reply = self.backend.generate(image, EXTRACTION_PROMPT)
            try:
                receipt = parse_receipt(reply)
            except ParseError:
                continue
            receipt.warnings = receipt.warnings + check_math(receipt)
            return receipt
        raise ExtractionError("The model didn't return receipt data.")
