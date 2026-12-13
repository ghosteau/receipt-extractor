"""The receipt data the API returns, with the normalization rules for model output."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, Field, PlainSerializer, field_validator, model_validator

CENT = Decimal("0.01")


class Category(StrEnum):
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


def parse_number(value: Any) -> Decimal | None:
    """Read a number the way receipts and models write it: "$1,234.50", "0.50-", "(0.50)", 3.49."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("expected a number")
    if isinstance(value, (int, Decimal)):
        number = Decimal(value)
    elif isinstance(value, float):
        number = Decimal(str(value))
    elif isinstance(value, str):
        text = value.strip().replace("$", "").replace(",", "").replace(" ", "")
        negative = False
        if text.startswith("(") and text.endswith(")"):
            text, negative = text[1:-1], True
        if text.endswith("-"):
            text, negative = text[:-1], True
        try:
            number = Decimal(text)
        except InvalidOperation:
            raise ValueError(f"not a number: {value!r}") from None
        if negative:
            number = -number
    else:
        raise ValueError("expected a number")
    if not number.is_finite():
        raise ValueError(f"not a number: {value!r}")
    return number


def parse_money(value: Any) -> Decimal | None:
    number = parse_number(value)
    if number is None:
        return None
    try:
        return number.quantize(CENT, rounding=ROUND_HALF_UP)
    except ArithmeticError:
        raise ValueError(f"not an amount of money: {value!r}") from None


def _number_for_json(value: Decimal) -> int | float:
    return int(value) if value == value.to_integral_value() else float(value)


Quantity = Annotated[Decimal, PlainSerializer(_number_for_json, return_type=int | float, when_used="json")]


class _Model(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def blank_strings_to_none(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: (None if isinstance(v, str) and not v.strip() else v) for k, v in data.items()}
        return data


class Merchant(_Model):
    name: str | None = None
    address: str | None = None
    phone: str | None = None


class Item(_Model):
    description: str | None = None
    quantity: Quantity | None = None
    unit_price: Decimal | None = None
    total: Decimal | None = None
    category: Category | None = None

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
        if value is None or isinstance(value, Category):
            return value
        text = str(value).strip().lower()
        for separator in (" & ", " and ", " ", "-"):
            text = text.replace(separator, "_")
        text = re.sub(r"_+", "_", text)
        return Category(text) if text in Category._value2member_map_ else Category.OTHER


class PaymentMethod(StrEnum):
    CASH = "cash"
    CARD = "card"
    GIFT_CARD = "gift_card"
    MOBILE = "mobile"
    OTHER = "other"


_MOBILE_WORDS = ("apple pay", "google pay", "samsung pay", "paypal", "venmo", "mobile", "wallet")
_CARD_WORDS = ("card", "credit", "debit", "visa", "master", "amex", "american express", "discover")


class Payment(_Model):
    method: PaymentMethod | None = None
    card_last4: str | None = None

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
        if value is None:
            return None
        digits = re.sub(r"\D", "", str(value))
        return digits[-4:] if len(digits) >= 4 else None


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DATE_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2})?)")


class Receipt(_Model):
    merchant: Merchant = Field(default_factory=Merchant)
    purchased_at: str | None = None
    currency: str | None = None
    items: list[Item] = Field(default_factory=list)
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    total: Decimal | None = None
    payment: Payment = Field(default_factory=Payment)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("subtotal", "tax", "total", mode="before")
    @classmethod
    def money_fields(cls, value: Any) -> Decimal | None:
        return parse_money(value)

    @field_validator("purchased_at", mode="before")
    @classmethod
    def iso_local_time(cls, value: Any) -> str | None:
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
        raise ValueError("expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS with no time zone")

    @field_validator("currency", mode="before")
    @classmethod
    def currency_code(cls, value: Any) -> str | None:
        if value is None:
            return None
        code = str(value).strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", code):
            raise ValueError("expected a 3-letter currency code")
        return code
