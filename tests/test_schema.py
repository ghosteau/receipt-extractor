from decimal import Decimal

import pytest
from pydantic import ValidationError

from receipt_extractor.schema import Category, Item, Merchant, Payment, Receipt


def test_money_accepts_strings_numbers_and_symbols():
    assert Item(total="$1,234.5").total == Decimal("1234.50")
    assert Item(total=3).total == Decimal("3.00")


def test_money_from_float_is_exact():
    assert Item(total=0.1 + 0.2).total == Decimal("0.30")


def test_money_trailing_minus_and_parentheses_are_negative():
    assert Item(total="0.50-").total == Decimal("-0.50")
    assert Item(total="(0.50)").total == Decimal("-0.50")


def test_unparseable_money_is_a_validation_error():
    with pytest.raises(ValidationError):
        Item(total="abc")


def test_blank_strings_become_null():
    item = Item(description="", total="  ")
    assert item.description is None and item.total is None


def test_money_serializes_as_two_decimal_string():
    assert Receipt(total="53.9").model_dump(mode="json")["total"] == "53.90"


def test_quantity_serializes_as_number():
    dumped = Receipt(items=[{"quantity": "1"}, {"quantity": "1.25"}]).model_dump(mode="json")
    assert [i["quantity"] for i in dumped["items"]] == [1, 1.25]


def test_card_last4_keeps_only_last_four_digits():
    assert Payment(card_last4="************4821").card_last4 == "4821"
    assert Payment(card_last4=4821).card_last4 == "4821"
    assert Payment(card_last4="21").card_last4 is None


def test_category_normalizes_case_spacing_and_unknowns():
    assert Item(category="Dairy").category is Category.DAIRY
    assert Item(category="Meat & Seafood").category is Category.MEAT_SEAFOOD
    assert Item(category="personal care").category is Category.PERSONAL_CARE
    assert Item(category="fruit").category is Category.OTHER


def test_purchased_at_normalizes_iso_local():
    assert Receipt(purchased_at="2026-12-13T14:32").purchased_at == "2026-12-13T14:32:00"
    assert Receipt(purchased_at="2026-12-13 14:32:05").purchased_at == "2026-12-13T14:32:05"
    assert Receipt(purchased_at="2026-12-13").purchased_at == "2026-12-13"


def test_purchased_at_rejects_other_formats():
    for bad in ("12/13/2026", "2026-13-45", "2026-12-13T25:00", "2026-12-13 around noon"):
        with pytest.raises(ValidationError):
            Receipt(purchased_at=bad)


def test_currency_uppercases_three_letter_codes():
    assert Receipt(currency="usd").currency == "USD"
    with pytest.raises(ValidationError):
        Receipt(currency="dollars")


def test_empty_receipt_has_defaults():
    r = Receipt()
    assert r.items == [] and r.warnings == []
    assert r.merchant == Merchant() and r.payment == Payment()


def test_absurdly_large_money_is_a_validation_error():
    with pytest.raises(ValidationError):
        Item(total="1e30")


def test_payment_method_is_normalized_and_never_keeps_digits():
    assert Payment(method="VISA 4111111111111111").method == "card"
    assert Payment(method="credit_card").method == "card"
    assert Payment(method="Debit").method == "card"
    assert Payment(method="Gift Card").method == "gift_card"
    assert Payment(method="Apple Pay").method == "mobile"
    assert Payment(method="CASH").method == "cash"
    assert Payment(method="check").method == "other"


def test_decimal_commas_are_not_thousands_separators():
    assert Item(total="12,50").total == Decimal("12.50")
    assert Item(total="1.234,50").total == Decimal("1234.50")
    assert Item(total="-0,50").total == Decimal("-0.50")
    assert Item(total="1,234").total == Decimal("1234.00")
    assert Item(total="1,234,567.89").total == Decimal("1234567.89")


def test_other_currency_symbols_are_ignored():
    assert Item(total="€3,49").total == Decimal("3.49")
    assert Item(total="£3.49").total == Decimal("3.49")


def test_purchased_at_drops_time_zone_and_fractions_but_keeps_the_printed_time():
    for text in (
        "2026-12-13T14:32:00Z",
        "2026-12-13T14:32:00-05:00",
        "2026-12-13T14:32:00.123",
        "2026-12-13T14:32+0000",
    ):
        assert Receipt(purchased_at=text).purchased_at == "2026-12-13T14:32:00"


@pytest.mark.parametrize("number", ["070000113871", "12345", "0002 01 0024"])
def test_a_number_that_cannot_be_a_card_is_refused(number):
    """A small model once gave a product's barcode as the card number."""
    with pytest.raises(ValidationError):
        Payment(card_last4=number)


@pytest.mark.parametrize(
    "number", ["4821", "************4821", "XXXX XXXX XXXX 4821", "Visa ending 4821", "4111 1111 1111 4821", 4821]
)
def test_real_card_formats_keep_the_last_four(number):
    assert Payment(card_last4=number).card_last4 == "4821"


def test_a_partly_masked_card_keeps_the_last_four():
    assert Payment(card_last4="411111******4821").card_last4 == "4821"


@pytest.mark.parametrize("line", ["2 x 2X4X8 PREMIUM STUD", "2X PREMIUM STUD", "2 @ PREMIUM STUD"])
def test_a_count_printed_in_front_of_the_name_is_the_quantity(line):
    """Gemma read a hardware store's receipt perfectly, but left the count in the description."""
    item = Item(description=line, unit_price="5.98", total="11.96")
    assert item.quantity == 2 and item.description == line


@pytest.mark.parametrize(
    "fields",
    [
        {"description": "2X4X8 PREMIUM STUD", "unit_price": "5.98", "total": "5.98"},  # a size, not a count
        {"description": "2 x STUD", "total": "11.96"},  # no unit price to confirm it with
        {"description": "PREMIUM STUD", "unit_price": "5.98", "total": "11.96"},
        {"description": "0 x STUD", "unit_price": "5.98", "total": "0.00"},
    ],
)
def test_a_count_is_only_believed_if_the_prices_agree(fields):
    assert Item(**fields).quantity is None


def test_a_quantity_the_model_gave_is_left_alone():
    assert Item(description="2 x STUD", quantity=3, unit_price="5.98", total="11.96").quantity == 3
