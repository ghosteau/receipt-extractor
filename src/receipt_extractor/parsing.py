"""Turns the model's text reply into a Receipt, blanking any field it can't read."""

import json
import re
from typing import Any, TypeGuard

from pydantic import ValidationError

from receipt_extractor.schema import Receipt

MAX_ROUNDS = 20
_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)
# Keys only a whole receipt has. ("total" is not one: line items have it too.) An object without
# any of them is a fragment, such as the merchant or one item from a reply that was cut off.
_RECEIPT_KEYS = {"merchant", "purchased_at", "currency", "items", "subtotal", "tax", "payment"}


class ParseError(Exception):
    """The model's reply held no usable JSON object."""


def _is_receipt_shaped(value: Any) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict) and (not value or not _RECEIPT_KEYS.isdisjoint(value))


def extract_json_object(text: str) -> dict[str, Any]:
    """Find the receipt's JSON object in a reply that may also have prose or code fences around it.

    Raises:
        ParseError: There isn't one.
    """
    cleaned = _FENCE.sub("", text)
    decoder = json.JSONDecoder()
    start = cleaned.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(cleaned, start)
        except (ValueError, RecursionError):
            value = None
        if _is_receipt_shaped(value):
            return value
        start = cleaned.find("{", start + 1)
    raise ParseError("The model's reply held no receipt JSON (it may have been cut off).")


def _render(loc: tuple[str | int, ...]) -> str:
    """("items", 1, "total") -> "items[1].total"."""
    path = str(loc[0])
    for part in loc[1:]:
        path += f"[{part}]" if isinstance(part, int) else f".{part}"
    return path


def _blank(data: dict[str, Any], loc: tuple[str | int, ...]) -> None:
    """Remove the one value that failed validation, or its whole top-level field if it can't be found."""
    parent: Any = data
    for key in loc[:-1]:
        try:
            parent = parent[key]
        except (KeyError, IndexError, TypeError):
            parent = None
            break
    leaf = loc[-1]
    if isinstance(parent, dict) and isinstance(leaf, str) and leaf in parent:
        parent.pop(leaf)
    elif isinstance(parent, list) and isinstance(leaf, int) and 0 <= leaf < len(parent):
        parent[leaf] = {}
    else:
        data.pop(str(loc[0]), None)


def parse_receipt(text: str) -> Receipt:
    """Read the model's reply into a Receipt.

    One bad value doesn't cost the whole receipt: it's blanked, with a warning that names it.
    Any warnings the model wrote itself are dropped.

    Raises:
        ParseError: The reply has no receipt in it.
    """
    data = extract_json_object(text)
    data.pop("warnings", None)
    data = {key: value for key, value in data.items() if value is not None}
    warnings: list[str] = []
    for _ in range(MAX_ROUNDS):
        try:
            receipt = Receipt.model_validate(data)
        except ValidationError as exc:
            for loc in dict.fromkeys(tuple(error["loc"]) for error in exc.errors()):
                _blank(data, loc)
                message = f"Couldn't read {_render(loc)}; left blank."
                if message not in warnings:
                    warnings.append(message)
            continue
        receipt.warnings = warnings
        return receipt
    raise ParseError("The model's reply couldn't be read as a receipt.")
