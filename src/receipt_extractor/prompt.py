"""The instructions every backend sends to the model along with the receipt photo."""

from receipt_extractor.schema import Category

_CATEGORIES = ", ".join(c.value for c in Category)

# No sample values here, only formats: small models copy a sample into the answer when they find nothing.
EXTRACTION_PROMPT = f"""You are reading a photo of a store receipt.
Reply with exactly one JSON object and nothing else: no explanation and no code fences.

Use exactly this shape:
{{
  "merchant": {{"name": string or null, "address": string or null, "phone": string or null}},
  "purchased_at": "YYYY-MM-DDTHH:MM:SS" or "YYYY-MM-DD" or null,
  "currency": 3-letter currency code such as "USD", or null,
  "items": [
    {{"description": string or null, "quantity": number or null, "unit_price": money or null,
      "total": money or null, "category": one of the categories below, or null}}
  ],
  "subtotal": money or null,
  "tax": money or null,
  "total": money or null,
  "payment": {{"method": "cash", "card", "gift_card", "mobile", "other" or null, "card_last4": string or null}}
}}

Rules:
- Copy what is printed. Never guess. If something is missing, cut off or unreadable, use null.
- Include every purchased line item, in the order printed, with its description as printed.
  Fees and deposits are items too.
- An item's price printed for its line goes in total. unit_price is only for a price per unit or per
  weight that is printed as well; otherwise it is null.
- Write money as a string in quotes, with a point and two decimals and no currency symbol.
- Discounts, coupons and savings lines are items with a negative total (starting with -) and category "discount".
- quantity is the count or weight printed for the line, or null if none is printed.
- purchased_at is the date and time printed on the receipt, in 24-hour time, with no time zone.
  If only the date is printed, give just "YYYY-MM-DD".
- subtotal is the amount before tax; total is the final amount charged.
- card_last4 is the last 4 digits printed for the card, usually after a row of * or X. If no card number is
  printed, as when paying with cash, use null. Never write more than 4 digits.
- category must be one of: {_CATEGORIES}.
- Write the JSON on one line, without indentation.
"""

# Added for a second attempt. Models run without randomness, so the same prompt would get the same reply.
RETRY_PROMPT = (
    EXTRACTION_PROMPT
    + """
Your previous reply could not be read as JSON. Reply again with only the JSON object: \
start with { and end with }, use double quotes, and leave no trailing commas.
"""
)

# Asked only about a receipt that looks sideways, once for each way it could be turned.
WHICH_WAY_UP_PROMPT = (
    "Look at the printed text in this photo. Toward which edge of the photo do the tops of the letters "
    "point? Reply with one word: top, right, bottom or left."
)
