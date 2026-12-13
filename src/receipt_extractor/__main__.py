"""Command line: `python -m receipt_extractor` serves the API; `... extract PHOTO` reads one receipt."""

import argparse
import sys
from pathlib import Path

from receipt_extractor.backends import BackendUnavailable, create_backend
from receipt_extractor.config import Settings
from receipt_extractor.extractor import ExtractionError, Extractor
from receipt_extractor.images import UnreadableImage, UnsupportedImageType, load_image


def _serve(settings: Settings) -> int:
    import uvicorn

    from receipt_extractor.api import create_app

    uvicorn.run(create_app(settings, create_backend(settings)), host=settings.host, port=settings.port)
    return 0


def _extract(settings: Settings, photo: Path) -> int:
    try:
        image = load_image(photo.read_bytes())
    except OSError as exc:
        print(f"Couldn't open {photo}: {exc.strerror or exc}", file=sys.stderr)
        return 1
    except (UnsupportedImageType, UnreadableImage):
        print(f"{photo} isn't a JPEG, PNG, WebP or HEIC photo.", file=sys.stderr)
        return 1
    try:
        backend = create_backend(settings)
        backend.load()
        receipt = Extractor(backend).extract(image)
    except ExtractionError:
        print("Couldn't read a receipt from this image. Try a clearer photo.", file=sys.stderr)
        return 1
    except BackendUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(receipt.model_dump_json(indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="receipt_extractor", description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="run the HTTP API (the default)")
    extract = commands.add_parser("extract", help="read one receipt photo and print its JSON")
    extract.add_argument("photo", type=Path)
    args = parser.parse_args(argv)

    settings = Settings()
    if args.command == "extract":
        return _extract(settings, args.photo)
    return _serve(settings)


if __name__ == "__main__":
    sys.exit(main())
