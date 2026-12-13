import json
from decimal import Decimal

import pytest

from receipt_extractor.parsing import ParseError, parse_receipt
from receipt_extractor.prompt import EXTRACTION_PROMPT
from receipt_extractor.schema import Category, Item, Merchant
from tests.fakes import SAMPLE_OUTPUT


def test_prompt_lists_every_category_and_key():
    for c in Category:
        assert c.value in EXTRACTION_PROMPT
    for key in ("merchant", "purchased_at", "currency", "items", "subtotal", "tax", "total", "card_last4", "null"):
        assert key in EXTRACTION_PROMPT


def test_parses_fenced_json():
    assert parse_receipt("```json\n" + SAMPLE_OUTPUT + "\n```").total == Decimal("3.17")


def test_parses_json_surrounded_by_prose():
    r = parse_receipt("Here is the receipt:\n" + SAMPLE_OUTPUT + "\nHope that helps!")
    assert r.payment.card_last4 == "4821" and r.warnings == []


def test_no_json_object_raises():
    for text in ("I can't read this receipt.", "[1, 2]", '{"total": '):
        with pytest.raises(ParseError):
            parse_receipt(text)


def test_unreadable_field_is_blanked_with_warning():
    data = json.loads(SAMPLE_OUTPUT) | {"total": "abc", "purchased_at": "12/13/2026"}
    r = parse_receipt(json.dumps(data))
    assert r.total is None and r.purchased_at is None
    assert "Couldn't read total; left blank." in r.warnings
    assert "Couldn't read purchased_at; left blank." in r.warnings


def test_bad_item_entry_and_wrong_shaped_object_are_blanked():
    data = json.loads(SAMPLE_OUTPUT) | {"merchant": "Fresh Mart"}
    data["items"] = ["oops"] + data["items"]
    r = parse_receipt(json.dumps(data))
    assert r.items[0] == Item() and r.merchant == Merchant()
    assert "Couldn't read items[0]; left blank." in r.warnings
    assert "Couldn't read merchant; left blank." in r.warnings


def test_bad_nested_field_is_blanked_with_dotted_path():
    data = json.loads(SAMPLE_OUTPUT)
    data["items"][1]["total"] = "lots"
    r = parse_receipt(json.dumps(data))
    assert r.items[1].total is None and r.items[1].description == "SAVINGS"
    assert "Couldn't read items[1].total; left blank." in r.warnings


def test_model_supplied_warnings_are_ignored():
    data = json.loads(SAMPLE_OUTPUT) | {"warnings": ["trust me"]}
    assert "trust me" not in parse_receipt(json.dumps(data)).warnings
