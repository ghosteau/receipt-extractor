"""Scores a model's receipt against a hand-checked one, for comparing models on your own receipts."""

import re
from collections import Counter
from typing import Any

from receipt_extractor.schema import Receipt


def _words(name: str | None) -> set[str]:
    return set(re.findall(r"\w+", re.sub(r"['\u2019]", "", name.lower()))) if name else set()


def _same_store(a: str | None, b: str | None) -> bool:
    """True for "Walmart" and "Walmart Supercenter": all of one name's words are in the other."""
    first, second = _words(a), _words(b)
    return bool(first and second) and (first <= second or second <= first)


def _date(value: str | None) -> str | None:
    return value[:10] if value else None


def score_receipt(expected: Receipt, actual: Receipt) -> dict[str, float]:
    """Score each field 1.0 if right and 0.0 if wrong, and "items" by the share of prices found.

    Fields the hand-checked receipt leaves blank are not scored, so they're missing from the result.
    The exception is the card: a model that reports one where none is printed is wrong.
    Store names match despite case, punctuation or extra words, and dates ignore the time.
    """
    pairs: dict[str, tuple[Any, Any]] = {
        "date": (_date(expected.purchased_at), _date(actual.purchased_at)),
        "subtotal": (expected.subtotal, actual.subtotal),
        "tax": (expected.tax, actual.tax),
        "total": (expected.total, actual.total),
    }
    scores = {key: float(want == got) for key, (want, got) in pairs.items() if want is not None}
    # Always scored: a blank here means no card number is printed, and inventing one is a serious mistake.
    scores["card"] = float(expected.payment.card_last4 == actual.payment.card_last4)
    if expected.merchant.name is not None:
        scores["merchant"] = float(_same_store(expected.merchant.name, actual.merchant.name))

    expected_totals = Counter(item.total for item in expected.items if item.total is not None)
    if expected_totals:
        actual_totals = Counter(item.total for item in actual.items if item.total is not None)
        found = sum((expected_totals & actual_totals).values())
        scores["items"] = found / sum(expected_totals.values())
    return scores
