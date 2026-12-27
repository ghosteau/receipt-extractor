from decimal import Decimal

import pytest

from receipt_extractor.evaluation import score_receipt
from receipt_extractor.parsing import parse_receipt
from receipt_extractor.schema import Merchant, Payment, Receipt
from tests.fakes import SAMPLE_OUTPUT


def test_perfect_match_scores_one():
    r = parse_receipt(SAMPLE_OUTPUT)
    assert score_receipt(r, r) == {
        "merchant": 1.0,
        "date": 1.0,
        "subtotal": 1.0,
        "tax": 1.0,
        "total": 1.0,
        "card": 1.0,
        "items": 1.0,
    }


def test_fields_are_compared_sensibly():
    exp = parse_receipt(SAMPLE_OUTPUT)
    act = exp.model_copy(
        update={"total": Decimal("3.18"), "purchased_at": "2026-12-13", "merchant": Merchant(name=" fresh  MART ")}
    )
    s = score_receipt(exp, act)
    assert s["total"] == 0.0 and s["date"] == 1.0 and s["merchant"] == 1.0


def test_missing_answer_scores_zero():
    exp = parse_receipt(SAMPLE_OUTPUT)
    act = exp.model_copy(update={"payment": Payment(), "purchased_at": None, "merchant": Merchant()})
    s = score_receipt(exp, act)
    assert s["card"] == 0.0 and s["date"] == 0.0 and s["merchant"] == 0.0


def test_fields_missing_from_expected_are_not_scored():
    exp = parse_receipt(SAMPLE_OUTPUT).model_copy(update={"tax": None, "items": []})
    s = score_receipt(exp, parse_receipt(SAMPLE_OUTPUT))
    assert "tax" not in s and "items" not in s


def test_items_scored_as_multiset_of_totals():
    exp = Receipt(items=[{"total": "3.49"}, {"total": "3.49"}, {"total": "1.00"}])
    act = Receipt(items=[{"total": "3.49"}, {"total": "1.00"}, {"total": "2.00"}])
    assert score_receipt(exp, act)["items"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("printed", "read", "score"),
    [
        ("Alexander's Hanover St.", "ALEXANDERS HANOVER ST", 1.0),
        ("Walmart", "Walmart Supercenter", 1.0),
        ("99¢ Only Stores", "99 Only Stores", 1.0),
        ("Target", "Walmart", 0.0),
        ("Target", "T", 0.0),
        ("Target", "...", 0.0),
    ],
)
def test_store_names_match_despite_punctuation_or_extra_words(printed, read, score):
    expected = Receipt(merchant=Merchant(name=printed))
    assert score_receipt(expected, Receipt(merchant=Merchant(name=read)))["merchant"] == score


def test_making_up_a_card_number_scores_zero():
    cash = Receipt(payment={"method": "cash"})
    assert score_receipt(cash, Receipt(payment={"card_last4": "1234"}))["card"] == 0.0
    assert score_receipt(cash, Receipt())["card"] == 1.0
