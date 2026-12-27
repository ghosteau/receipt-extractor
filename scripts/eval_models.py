"""Compare vision models on your own receipts.

1. Put 5-10 receipt photos in eval/receipts/ (that folder is never committed).
2. Run with --write-drafts. For every photo without an answer file, the first model
   writes <photo>.draft.json.
3. Correct each draft by hand and rename it <photo>.json. That is the right answer.
4. Run again without --write-drafts to get one row of scores per model.

A receipt the model fails on scores zero. Fields an answer leaves blank aren't scored,
except the card: leave it blank only if the receipt shows no card number.
"""

import argparse
import sys
import time
from pathlib import Path
from statistics import mean

from PIL import Image
from pydantic import ValidationError

from receipt_extractor.backends import BackendUnavailable, create_backend
from receipt_extractor.backends.base import ReplyCutOff
from receipt_extractor.config import Settings
from receipt_extractor.evaluation import score_receipt
from receipt_extractor.extractor import ExtractionError, Extractor
from receipt_extractor.images import UnreadableImage, UnsupportedImageType, load_image
from receipt_extractor.schema import Receipt

DEFAULT_MODELS = ["google/gemma-4-12B-it", "meta-llama/Llama-3.2-11B-Vision-Instruct"]
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
COLUMNS = ["merchant", "date", "subtotal", "tax", "total", "card", "items"]


def open_photos(photos: list[Path]) -> dict[Path, Image.Image]:
    """Open every photo up front, leaving out (and naming) any that can't be read."""
    images = {}
    for photo in photos:
        try:
            images[photo] = load_image(photo.read_bytes())
        except (OSError, UnreadableImage, UnsupportedImageType) as exc:
            print(f"Skipping {photo.name}: can't open it ({exc}).", file=sys.stderr)
    return images


def read_answers(photos: list[Path]) -> dict[Path, Receipt]:
    """Read the hand-checked answer next to each photo, where there is one.

    Raises:
        ValueError: An answer file has a mistake in it. The message names the file.
    """
    answers = {}
    for photo in photos:
        path = photo.with_suffix(".json")
        if not path.exists():
            continue
        try:
            # utf-8-sig, because some Windows editors put a marker at the start of the file.
            answers[photo] = Receipt.model_validate_json(path.read_text(encoding="utf-8-sig"))
        except ValidationError as exc:
            raise ValueError(f"{path.name} has a mistake in it: {exc}") from None
    return answers


def read_receipts(model_id: str, images: dict[Path, Image.Image]):
    """Load a model and yield (photo, receipt, seconds) for each image, then free the model.

    The receipt is empty if the model failed on that photo.
    """
    settings = Settings(backend="local", model_id=model_id)
    backend = create_backend(settings)
    print(f"Loading {model_id} ...", flush=True)
    try:
        backend.load()
        extractor = Extractor(backend, auto_crop=settings.auto_crop)
        for photo, image in images.items():
            start = time.monotonic()
            try:
                receipt = extractor.extract(image, deadline=start + settings.extract_timeout_s)
            except (ExtractionError, ReplyCutOff, BackendUnavailable) as exc:
                print(f"  {photo.name}: failed: {exc}", flush=True)
                receipt = Receipt()
            yield photo, receipt, time.monotonic() - start
    finally:
        backend.unload()


def write_drafts(model_id: str, images: dict[Path, Image.Image]) -> None:
    """Save what the model reads as <photo>.draft.json, for a person to correct."""
    for photo, receipt, _ in read_receipts(model_id, images):
        draft = photo.with_name(photo.stem + ".draft.json")
        draft.write_text(receipt.model_dump_json(indent=2, exclude={"warnings"}), encoding="utf-8")
        print(f"  wrote {draft.name}", flush=True)


def evaluate(model_id: str, images: dict[Path, Image.Image], answers: dict[Path, Receipt]) -> dict:
    """Score one model on every photo that has an answer. Returns a row for `print_row`."""
    seconds: list[float] = []
    scores: dict[str, list[float]] = {column: [] for column in COLUMNS}
    for photo, receipt, taken in read_receipts(model_id, images):
        seconds.append(taken)
        result = score_receipt(answers[photo], receipt)
        for key, value in result.items():
            scores[key].append(value)
        missed = [f"{key} {value:.0%}" if key == "items" else key for key, value in result.items() if value < 1]
        print(
            f"  {photo.name}: {taken:.1f} s, " + (f"missed {', '.join(missed)}" if missed else "all right"), flush=True
        )
    return {
        "model": model_id,
        "scored": len(seconds),
        "seconds": mean(seconds) if seconds else None,
        "scores": {key: (mean(values) if values else None) for key, values in scores.items()},
    }


def print_header(width: int) -> None:
    print(f"{'model':<{width}}  receipts  sec/receipt  " + "  ".join(f"{c:>8}" for c in COLUMNS))


def print_row(row: dict, width: int) -> None:
    secs = f"{row['seconds']:.1f}" if row["seconds"] is not None else "-"
    cells = "  ".join(
        f"{row['scores'][c] * 100:>7.0f}%" if row["scores"][c] is not None else f"{'-':>8}" for c in COLUMNS
    )
    print(f"{row['model']:<{width}}  {row['scored']:>8}  {secs:>11}  {cells}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run the comparison. Returns 0, or 1 if anything stopped a model from being compared."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("eval/receipts"), help="folder of photos and answers")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Hugging Face model IDs to compare")
    parser.add_argument("--write-drafts", action="store_true", help="write <photo>.draft.json where no answer exists")
    args = parser.parse_args(argv)

    if not args.data.is_dir():
        print(f"No folder at {args.data}. Put your receipt photos there first.", file=sys.stderr)
        return 1
    photos = sorted(p for p in args.data.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    if not photos:
        print(f"No photos in {args.data}.", file=sys.stderr)
        return 1
    by_answer: dict[Path, Path] = {}
    for photo in photos:
        other = by_answer.setdefault(photo.with_suffix(".json"), photo)
        if other != photo:
            print(f"{other.name} and {photo.name} would share one answer file. Rename one of them.", file=sys.stderr)
            return 1

    if args.write_drafts:
        write_drafts(args.models[0], open_photos([p for p in photos if not p.with_suffix(".json").exists()]))
        print("Correct each .draft.json and rename it to <photo>.json, then run again without --write-drafts.")
        return 0

    try:
        answers = read_answers(photos)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not answers:
        print("No answer files yet. Run with --write-drafts first.", file=sys.stderr)
        return 1
    images = open_photos(list(answers))

    failed = False
    width = max(len("model"), *(len(model) for model in args.models))
    for model in args.models:
        try:
            row = evaluate(model, images, answers)
        except Exception as exc:
            # Loading can fail in many ways (no access, no memory, no disk). The others can still run.
            print(f"{model} couldn't be compared: {exc}", file=sys.stderr)
            failed = True
            continue
        # After every model, so a crash later on doesn't lose results that took an hour to get.
        print_header(width)
        print_row(row, width)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
