"""Compare vision models on your own receipts.

1. Put 5-10 receipt photos in eval/receipts/ (that folder is never committed).
2. Run with --write-drafts. For every photo without an answer file, the first model
   writes <photo>.draft.json.
3. Correct each draft by hand and rename it <photo>.json. That is the right answer.
4. Run again without --write-drafts to get one row of scores per model.
"""

import argparse
import sys
import time
from pathlib import Path
from statistics import mean

from receipt_extractor.backends import create_backend
from receipt_extractor.config import Settings
from receipt_extractor.evaluation import score_receipt
from receipt_extractor.extractor import ExtractionError, Extractor
from receipt_extractor.images import load_image
from receipt_extractor.schema import Receipt

DEFAULT_MODELS = ["meta-llama/Llama-3.2-11B-Vision-Instruct", "google/gemma-3-12b-it"]
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
COLUMNS = ["merchant", "date", "subtotal", "tax", "total", "card", "items"]


def evaluate(model_id: str, photos: list[Path], write_drafts: bool) -> dict:
    backend = create_backend(Settings(backend="local", model_id=model_id))
    print(f"Loading {model_id} ...", flush=True)
    backend.load()
    extractor = Extractor(backend)
    seconds: list[float] = []
    scores: dict[str, list[float]] = {column: [] for column in COLUMNS}
    scored = 0
    try:
        for photo in photos:
            answer = photo.with_suffix(".json")
            if not answer.exists() and not write_drafts:
                continue
            start = time.perf_counter()
            try:
                receipt = extractor.extract(load_image(photo.read_bytes()))
            except ExtractionError:
                receipt = Receipt()
            seconds.append(time.perf_counter() - start)
            if answer.exists():
                expected = Receipt.model_validate_json(answer.read_text(encoding="utf-8"))
                for key, value in score_receipt(expected, receipt).items():
                    scores[key].append(value)
                scored += 1
            else:
                draft = photo.with_name(photo.stem + ".draft.json")
                draft.write_text(receipt.model_dump_json(indent=2, exclude={"warnings"}), encoding="utf-8")
                print(f"  wrote {draft.name}")
    finally:
        backend.unload()
    return {
        "model": model_id,
        "scored": scored,
        "seconds": mean(seconds) if seconds else None,
        "scores": {key: (mean(values) if values else None) for key, values in scores.items()},
    }


def print_table(rows: list[dict]) -> None:
    width = max(len("model"), *(len(row["model"]) for row in rows))
    print(f"{'model':<{width}}  receipts  sec/receipt  " + "  ".join(f"{c:>8}" for c in COLUMNS))
    for row in rows:
        secs = f"{row['seconds']:.1f}" if row["seconds"] is not None else "-"
        cells = "  ".join(
            f"{row['scores'][c] * 100:>7.0f}%" if row["scores"][c] is not None else f"{'-':>8}" for c in COLUMNS
        )
        print(f"{row['model']:<{width}}  {row['scored']:>8}  {secs:>11}  {cells}")


def main(argv: list[str] | None = None) -> int:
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

    if args.write_drafts:
        evaluate(args.models[0], photos, write_drafts=True)
        print("Correct each .draft.json and rename it to <photo>.json, then run again without --write-drafts.")
        return 0
    if not any(p.with_suffix(".json").exists() for p in photos):
        print("No answer files yet. Run with --write-drafts first.", file=sys.stderr)
        return 1
    print_table([evaluate(model, photos, write_drafts=False) for model in args.models])
    return 0


if __name__ == "__main__":
    sys.exit(main())
