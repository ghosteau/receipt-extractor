"""Shared test doubles and sample data."""

import json

SAMPLE_OUTPUT = json.dumps(
    {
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
    },
    indent=2,
)
