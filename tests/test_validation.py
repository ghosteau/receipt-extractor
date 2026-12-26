from receipt_extractor.schema import Receipt
from receipt_extractor.validation import check_math


def make(totals, subtotal, tax, total):
    return Receipt(items=[{"total": t} for t in totals], subtotal=subtotal, tax=tax, total=total)


def test_consistent_receipt_has_no_warnings():
    assert check_math(make(["3.49", "-0.50"], "2.99", "0.18", "3.17")) == []


def test_items_not_matching_subtotal():
    assert check_math(make(["51.60"], "52.10", "1.84", "53.94")) == [
        "Items add up to 51.60 but the receipt's subtotal is 52.10."
    ]


def test_one_cent_rounding_is_allowed():
    assert check_math(make(["2.98"], "2.99", "0.18", "3.17")) == []


def test_total_not_matching_subtotal_plus_tax():
    assert check_math(make(["2.99"], "2.99", "0.18", "3.27")) == [
        "Subtotal plus tax is 3.17 but the receipt's total is 3.27."
    ]


def test_missing_tax_counts_as_zero():
    assert check_math(make(["2.99"], "2.99", None, "2.99")) == []


def test_missing_subtotal_and_total_warn():
    assert check_math(make(["2.99"], None, None, None)) == [
        "Couldn't read the receipt's subtotal.",
        "Couldn't read the receipt's total.",
    ]


def test_unreadable_item_price_skips_item_check():
    assert check_math(make(["3.49", None], "9.99", "0.00", "9.99")) == [
        "Couldn't read the price of 1 item(s), so the items weren't checked against the subtotal."
    ]


def test_no_items_warns():
    assert check_math(make([], "2.99", "0.18", "3.17")) == ["Couldn't read any items."]


def _receipt(prices, **amounts):
    return Receipt(items=[{"description": "X", "total": p} for p in prices], **amounts)


def test_a_total_of_zero_is_flagged():
    """Zeros add up, so a receipt read as all zeros used to pass with no warning."""
    warnings = check_math(_receipt(["0.00"], subtotal="0.00", tax="0.00", total="0.00"))
    assert warnings == ["The total is 0.00, which usually means the amounts weren't read. Check it by hand."]


def test_items_are_checked_against_the_total_when_no_subtotal_is_printed():
    warnings = check_math(_receipt(["2.00", "3.00"], tax="0.40", total="9.99"))
    assert "Items plus tax come to 5.40 but the receipt's total is 9.99." in warnings


def test_no_mismatch_when_items_and_tax_reach_the_total_without_a_subtotal():
    warnings = check_math(_receipt(["2.00", "3.00"], tax="0.40", total="5.40"))
    assert warnings == ["Couldn't read the receipt's subtotal."]


def test_an_unreadable_price_is_not_reported_as_a_mismatch_with_the_total():
    warnings = check_math(_receipt(["2.00", None], total="9.99"))
    assert not any("come to" in w for w in warnings)
