"""The receipt data the API returns, and the rules for tidying what a model writes into it.

Models are loose about format: they write money as "$3.49" or 3.49, card numbers with
asterisks, categories in title case. The validators here turn all of that into one
predictable shape, and reject what can't be read so the caller can blank it.

Descriptions on the fields are published: they appear on the API's /docs page and in
/openapi.json, so write them for the people calling the API.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator, model_validator
from pydantic.config import JsonDict

CENT = Decimal("0.01")
_CURRENCY_SYMBOLS_AND_SPACES = re.compile(r"[$€£¥\s]")
# "12,50", "1.234,50" and "0,500", but not "1,234", where the comma separates thousands.
_DECIMAL_COMMA = re.compile(r"[+-]?(?:(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}|0,\d+)")


# "2 x STUD" and "2 @ STUD". The space after it keeps sizes such as "2X4X8" from counting.
_LEADING_COUNT = re.compile(r"([1-9]\d{0,2})\s*[xX@]\s+\S")


class Category(StrEnum):
    """What kind of thing a line item is. A fixed list, so spending can be added up by category."""

    PRODUCE = "produce"
    DAIRY = "dairy"
    MEAT_SEAFOOD = "meat_seafood"
    BAKERY = "bakery"
    PANTRY = "pantry"
    FROZEN = "frozen"
    BEVERAGES = "beverages"
    SNACKS = "snacks"
    ALCOHOL = "alcohol"
    HOUSEHOLD = "household"
    PERSONAL_CARE = "personal_care"
    DISCOUNT = "discount"
    OTHER = "other"


class PaymentMethod(StrEnum):
    """How the receipt was paid."""

    CASH = "cash"
    CARD = "card"
    GIFT_CARD = "gift_card"
    MOBILE = "mobile"
    OTHER = "other"


def parse_number(value: Any) -> Decimal | None:
    """Read a number the way receipts and models write it.

    Handles "$1,234.50", "12,50", "1.234,50", "0.50-", "(0.50)" and plain numbers. A trailing
    minus or parentheses mean negative. None stays None.

    Raises:
        ValueError: The value isn't a finite number.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("expected a number")
    if isinstance(value, (int, Decimal)):
        number = Decimal(value)
    elif isinstance(value, float):
        # Through str(), so 3.49 becomes exactly 3.49 and not 3.4900000000000002131...
        number = Decimal(str(value))
    elif isinstance(value, str):
        text = _CURRENCY_SYMBOLS_AND_SPACES.sub("", value)
        negative = False
        if text.startswith("(") and text.endswith(")"):
            text, negative = text[1:-1], True
        if text.endswith("-"):
            text, negative = text[:-1], True
        if _DECIMAL_COMMA.fullmatch(text):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
        try:
            number = Decimal(text)
        except InvalidOperation:
            raise ValueError("not a number") from None
        if negative:
            number = -number
    else:
        raise ValueError("expected a number")
    if not number.is_finite():
        raise ValueError("not a number")
    return number


def parse_money(value: Any) -> Decimal | None:
    """Read an amount of money, rounded to the cent. See `parse_number` for accepted formats.

    Raises:
        ValueError: The value isn't a number, or is too large to be an amount of money.
    """
    number = parse_number(value)
    if number is None:
        return None
    try:
        return number.quantize(CENT, rounding=ROUND_HALF_UP)
    except ArithmeticError:
        raise ValueError("not an amount of money") from None


def _number_for_json(value: Decimal) -> int | float:
    return int(value) if value == value.to_integral_value() else float(value)


# Unlike money, a quantity is a plain JSON number: 1, or 1.234 for something sold by weight.
Quantity = Annotated[Decimal, PlainSerializer(_number_for_json, return_type=int | float, when_used="json")]


class _Model(BaseModel):
    """Base for the receipt models: treats blank strings from the model as missing."""

    @model_validator(mode="before")
    @classmethod
    def blank_strings_to_none(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: (None if isinstance(v, str) and not v.strip() else v) for k, v in data.items()}
        return data


class Merchant(_Model):
    """The store that issued the receipt."""

    name: str | None = Field(None, description="Store name as printed.")
    address: str | None = Field(None, description="Street address as printed, on one line.")
    phone: str | None = Field(None, description="Phone number as printed.")


class Item(_Model):
    """One line of the receipt: something bought, or a discount."""

    description: str | None = Field(None, description="The line as printed, abbreviations included.")
    quantity: Quantity | None = Field(None, description="Count or weight, if the receipt prints one.")
    unit_price: Decimal | None = Field(None, description='Price of one unit, as a decimal string like "3.49".')
    total: Decimal | None = Field(
        None, description='Price of the whole line, as a decimal string. Negative for a discount: "-0.50".'
    )
    category: Category | None = Field(
        None, description="The model's best guess at the kind of item. Anything unrecognized is `other`."
    )

    @field_validator("unit_price", "total", mode="before")
    @classmethod
    def money_fields(cls, value: Any) -> Decimal | None:
        return parse_money(value)

    @field_validator("quantity", mode="before")
    @classmethod
    def quantity_field(cls, value: Any) -> Decimal | None:
        return parse_number(value)

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value: Any) -> Category | None:
        """Accept "Meat & Seafood" for meat_seafood, and file anything unknown under other."""
        if value is None or isinstance(value, Category):
            return value
        text = str(value).strip().lower()
        for separator in (" & ", " and ", " ", "-"):
            text = text.replace(separator, "_")
        try:
            return Category(re.sub(r"_+", "_", text))
        except ValueError:
            return Category.OTHER

    @model_validator(mode="after")
    def count_in_description(self) -> Self:
        """Fill in a quantity the model left in the description, if the prices confirm it."""
        if self.quantity is None and self.unit_price and self.total is not None:
            match = _LEADING_COUNT.match(self.description or "")
            if match and int(match.group(1)) * self.unit_price == self.total:
                self.quantity = Decimal(match.group(1))
        return self


_MOBILE_WORDS = ("apple pay", "google pay", "samsung pay", "paypal", "venmo", "mobile", "wallet")
_CARD_WORDS = ("card", "credit", "debit", "visa", "master", "amex", "american express", "discover")


class Payment(_Model):
    """How the receipt was paid. Never holds more than the last 4 digits of a card."""

    method: PaymentMethod | None = Field(None, description="How it was paid. Anything unrecognized is `other`.")
    card_last4: str | None = Field(
        None, description='Last 4 digits of the card, as a string so leading zeros survive: "0421".'
    )

    @field_validator("method", mode="before")
    @classmethod
    def normalize_method(cls, value: Any) -> PaymentMethod | None:
        """Map whatever the model wrote to a fixed list, so no card number can ride along in it."""
        if value is None or isinstance(value, PaymentMethod):
            return value
        text = str(value).strip().lower().replace("_", " ").replace("-", " ")
        if "gift" in text:
            return PaymentMethod.GIFT_CARD
        if any(word in text for word in _MOBILE_WORDS):
            return PaymentMethod.MOBILE
        if "cash" in text:
            return PaymentMethod.CASH
        if any(word in text for word in _CARD_WORDS):
            return PaymentMethod.CARD
        return PaymentMethod.OTHER

    @field_validator("card_last4", mode="before")
    @classmethod
    def keep_last_four_digits(cls, value: Any) -> str | None:
        """Drop everything but the last 4 digits, however much of the number the model wrote.

        Refuses digits that can't come from a card, such as a barcode. A card shows 4 digits, or
        more with some masked by * or X, or all 13 to 19.
        """
        if value is None:
            return None
        text = str(value)
        digits = re.sub(r"\D", "", text)
        if len(digits) < 4:
            return None
        masked = re.search(r"[*xX•]{2}", text)
        if len(digits) > 4 and not masked and not 13 <= len(digits) <= 19:
            raise ValueError("not a card number")
        return digits[-4:]


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DATE_TIME = re.compile(
    r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2})?)(?:\.\d+)?\s*(?:Z|[+-]\d{2}:?\d{2})?", re.IGNORECASE
)

_EXAMPLE: JsonDict = {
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
    "warnings": [],
}


class Receipt(_Model):
    """Everything read from one receipt.

    Money is always a string with two decimals, so no cents are lost to rounding in clients
    that read JSON numbers as floats. Any field the model couldn't read is null, not a guess.
    """

    model_config = ConfigDict(json_schema_extra={"examples": [_EXAMPLE]})

    merchant: Merchant = Field(default_factory=Merchant, description="The store.")
    purchased_at: str | None = Field(
        None,
        description=(
            "When the purchase was made, as printed: `YYYY-MM-DDTHH:MM:SS`, or just `YYYY-MM-DD` if no time "
            "was readable. Local time at the store; receipts don't print a time zone."
        ),
    )
    currency: str | None = Field(None, description="Three-letter currency code, such as `USD`.")
    items: list[Item] = Field(default_factory=list, description="Every line item, in the order printed.")
    subtotal: Decimal | None = Field(None, description="Amount before tax, as a decimal string.")
    tax: Decimal | None = Field(None, description="Total tax, as a decimal string.")
    total: Decimal | None = Field(None, description="Final amount charged, as a decimal string.")
    payment: Payment = Field(default_factory=Payment, description="How it was paid.")
    warnings: list[str] = Field(
        default_factory=list,
        description=(
            "Plain-English notes on anything worth checking by hand, such as items that don't add up to the "
            "subtotal. Worked out by code, not by the model. Empty means every check passed."
        ),
    )

    @field_validator("subtotal", "tax", "total", mode="before")
    @classmethod
    def money_fields(cls, value: Any) -> Decimal | None:
        return parse_money(value)

    @field_validator("purchased_at", mode="before")
    @classmethod
    def iso_local_time(cls, value: Any) -> str | None:
        """Normalize to ISO format. A time zone or fraction of a second is the model's invention: drop it."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("expected an ISO date or date-time string")
        text = value.strip()
        if _DATE.fullmatch(text):
            return date.fromisoformat(text).isoformat()
        match = _DATE_TIME.fullmatch(text)
        if match:
            moment = datetime.fromisoformat(f"{match.group(1)}T{match.group(2)}")
            return moment.strftime("%Y-%m-%dT%H:%M:%S")
        raise ValueError("expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS")

    @field_validator("currency", mode="before")
    @classmethod
    def currency_code(cls, value: Any) -> str | None:
        if value is None:
            return None
        code = str(value).strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", code):
            raise ValueError("expected a 3-letter currency code")
        return code
