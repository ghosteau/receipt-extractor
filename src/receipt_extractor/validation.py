"""Checks that a receipt's numbers add up. Warnings come from code, never from the model."""

from decimal import Decimal

from receipt_extractor.schema import Receipt

TOLERANCE = Decimal("0.01")


def _mismatch(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) > TOLERANCE


def check_math(receipt: Receipt) -> list[str]:
    """Compare the items with the subtotal, and the subtotal plus tax with the total.

    Without a subtotal, the items plus tax are compared with the total instead. A total of zero is
    flagged too: a receipt misread as all zeros would otherwise add up perfectly.

    Returns one plain-English sentence per problem, including amounts that couldn't be read.
    An empty list means it all adds up.
    """
    warnings: list[str] = []
    totals = [item.total for item in receipt.items]
    unreadable = sum(1 for t in totals if t is None)

    if not totals:
        warnings.append("Couldn't read any items.")
    elif unreadable:
        warnings.append(
            f"Couldn't read the price of {unreadable} item(s), "
            "so the items weren't checked against the subtotal."
        )
    elif receipt.subtotal is not None:
        items_sum = sum(totals, Decimal("0"))
        if _mismatch(items_sum, receipt.subtotal):
            warnings.append(
                f"Items add up to {items_sum:.2f} but the receipt's subtotal is {receipt.subtotal:.2f}."
            )

    if receipt.subtotal is None:
        warnings.append("Couldn't read the receipt's subtotal.")
    if receipt.total is None:
        warnings.append("Couldn't read the receipt's total.")

    elif receipt.total == 0:
        warnings.append("The total is 0.00, which usually means the amounts weren't read. Check it by hand.")

    if receipt.subtotal is None and receipt.total is not None and totals and not unreadable:
        expected = sum(totals, receipt.tax or Decimal("0"))
        if _mismatch(expected, receipt.total):
            warnings.append(
                f"Items plus tax come to {expected:.2f} but the receipt's total is {receipt.total:.2f}."
            )

    if receipt.subtotal is not None and receipt.total is not None:
        expected = receipt.subtotal + (receipt.tax or Decimal("0"))
        if _mismatch(expected, receipt.total):
            warnings.append(
                f"Subtotal plus tax is {expected:.2f} but the receipt's total is {receipt.total:.2f}."
            )

    return warnings
