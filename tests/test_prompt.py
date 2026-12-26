import re

from receipt_extractor.prompt import EXTRACTION_PROMPT, RETRY_PROMPT
from receipt_extractor.schema import Category


def test_no_example_card_number_for_a_model_to_copy():
    """Given "1234" as the example, a small model reported card 1234 on receipts paid in cash."""
    assert not re.search(r"\d{4}", EXTRACTION_PROMPT)
    assert not re.search(r"\d{4}", RETRY_PROMPT)


def test_every_category_is_offered():
    assert all(category.value in EXTRACTION_PROMPT for category in Category)


def test_no_example_amounts_for_a_model_to_copy():
    """Given "0.00" as the example, a small model reported a $13.92 lunch as costing 0.00."""
    assert not re.search(r"\d\.\d", EXTRACTION_PROMPT + RETRY_PROMPT)


def test_says_where_an_items_price_goes():
    """Left unsaid, Gemma put every price in unit_price and left total blank."""
    assert "price printed for its line goes in total" in EXTRACTION_PROMPT
