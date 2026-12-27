"""Turn receipt photos into JSON.

With no command, runs the HTTP API. Settings come from environment variables or a .env file;
see .env.example.
"""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from receipt_extractor.backends import BackendUnavailable, create_backend
from receipt_extractor.backends.base import ReplyCutOff, ReplyStuck
from receipt_extractor.backends.hardware import ConfigError
from receipt_extractor.config import Settings
from receipt_extractor.extractor import ExtractionError, Extractor
from receipt_extractor.images import UnreadableImage, UnsupportedImageType, load_image


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def _explain(error: ValidationError) -> str:
    """Describe bad settings by the names people type, such as PORT, without echoing their values."""
    lines = []
    for problem in error.errors():
        name = "_".join(str(part) for part in problem["loc"]).upper()
        message = problem["msg"].removeprefix("Value error, ")
        lines.append(f"{name}: {message}" if name else message)
    return "\n".join(lines)


def _serve(settings: Settings) -> int:
    import uvicorn

    from receipt_extractor.api import create_app

    uvicorn.run(create_app(settings, create_backend(settings)), host=settings.host, port=settings.port)
    return 0


def _extract(settings: Settings, photo: Path) -> int:
    try:
        image = load_image(photo.read_bytes())
    except OSError as exc:
        return _fail(f"Couldn't open {photo}: {exc.strerror or exc}")
    except (UnsupportedImageType, UnreadableImage):
        return _fail(f"{photo} isn't a JPEG, PNG, WebP or HEIC photo.")
    try:
        backend = create_backend(settings)
        backend.load()
        receipt = Extractor(backend, auto_crop=settings.auto_crop).extract(image)
    except ExtractionError:
        return _fail("Couldn't read a receipt from this image. Try a clearer photo.")
    except ReplyStuck:
        return _fail("The model got stuck repeating itself. Is the photo sideways or blurry?")
    except ReplyCutOff:
        return _fail("The model's reply was cut off before it finished the receipt. Raise MAX_NEW_TOKENS.")
    except (BackendUnavailable, ConfigError) as exc:
        return _fail(str(exc))
    # Redirected output on Windows uses a legacy encoding without letters like "Ż". Escaping them
    # keeps the file valid JSON whatever the encoding; on screen, show them as they are.
    print(json.dumps(receipt.model_dump(mode="json"), indent=2, ensure_ascii=not sys.stdout.isatty()))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command line. Returns the exit code: 0 for success, 1 for a problem already explained."""
    parser = argparse.ArgumentParser(
        prog="receipt-extractor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="run the HTTP API (the default)")
    extract = commands.add_parser("extract", help="read one receipt photo and print its JSON")
    extract.add_argument("photo", type=Path, help="a JPEG, PNG, WebP or HEIC photo")
    args = parser.parse_args(argv)

    try:
        settings = Settings()
    except ValidationError as exc:
        return _fail(_explain(exc))
    if args.command == "extract":
        return _extract(settings, args.photo)
    return _serve(settings)


if __name__ == "__main__":
    sys.exit(main())
