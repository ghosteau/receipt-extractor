"""Scores a model's receipt against a hand-checked one, for comparing models on your own receipts."""

from collections import Counter
from typing import Any

from receipt_extractor.schema import Receipt


def _name(value: str | None) -> str | None:
    return " ".join(value.lower().split()) if value else None


def _date(value: str | None) -> str | None:
    return value[:10] if value else None


def score_receipt(expected: Receipt, actual: Receipt) -> dict[str, float]:
    """1.0 or 0.0 per field, plus the share of expected item prices found. Fields the
    hand-checked receipt leaves blank are not scored."""
    pairs: dict[str, tuple[Any, Any]] = {
        "merchant": (_name(expected.merchant.name), _name(actual.merchant.name)),
        "date": (_date(expected.purchased_at), _date(actual.purchased_at)),
        "subtotal": (expected.subtotal, actual.subtotal),
        "tax": (expected.tax, actual.tax),
        "total": (expected.total, actual.total),
        "card": (expected.payment.card_last4, actual.payment.card_last4),
    }
    scores = {key: float(want == got) for key, (want, got) in pairs.items() if want is not None}

    expected_totals = Counter(item.total for item in expected.items if item.total is not None)
    if expected_totals:
        actual_totals = Counter(item.total for item in actual.items if item.total is not None)
        found = sum((expected_totals & actual_totals).values())
        scores["items"] = found / sum(expected_totals.values())
    return scores
