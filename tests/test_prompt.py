import re

from receipt_extractor.prompt import EXTRACTION_PROMPT, RETRY_PROMPT
from receipt_extractor.schema import Category


def test_no_example_card_number_for_a_model_to_copy():
    """Given "1234" as the example, a small model reported card 1234 on receipts paid in cash."""
    assert not re.search(r"\d{4}", EXTRACTION_PROMPT)
    assert not re.search(r"\d{4}", RETRY_PROMPT)


def test_every_category_is_offered():
    assert all(category.value in EXTRACTION_PROMPT for category in Category)
