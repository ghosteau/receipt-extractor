"""Draws a made-up grocery receipt for smoke tests: tests/fixtures/sample_receipt.png."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LINES = [
    ("FRESH MART", None),
    ("123 Main St, Columbus, OH", None),
    ("12/13/2026  14:32", None),
    ("", None),
    ("WHOLE MILK 1GAL", "3.49"),
    ("BANANAS", "1.27"),
    ("WHEAT BREAD", "2.99"),
    ("SAVINGS", "-0.50"),
    ("", None),
    ("SUBTOTAL", "7.25"),
    ("TAX", "0.44"),
    ("TOTAL", "7.69"),
    ("", None),
    ("VISA ************4821", None),
]
WIDTH, MARGIN, LINE_HEIGHT = 600, 30, 42
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "sample_receipt.png"


def main() -> None:
    font = ImageFont.load_default(size=28)
    image = Image.new("RGB", (WIDTH, MARGIN * 2 + LINE_HEIGHT * len(LINES)), "white")
    draw = ImageDraw.Draw(image)
    for row, (left, right) in enumerate(LINES):
        y = MARGIN + row * LINE_HEIGHT
        draw.text((MARGIN, y), left, fill="black", font=font)
        if right is not None:
            draw.text((WIDTH - MARGIN, y), right, fill="black", font=font, anchor="ra")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
