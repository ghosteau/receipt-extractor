"""The HTTP API: upload a receipt photo, get receipt JSON back.

Two endpoints: `POST /receipts/extract` reads a receipt, and `GET /health` says whether the
model is ready. Interactive documentation is served at /docs.

Every error has the same shape, `{"detail": "a sentence you can show to a person"}`.
"""

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from receipt_extractor import __version__
from receipt_extractor.backends.base import Backend, BackendUnavailable, DeadlineExceeded, ReplyCutOff, ReplyStuck
from receipt_extractor.backends.hardware import ConfigError
from receipt_extractor.config import Settings
from receipt_extractor.extractor import ExtractionError, Extractor, ExtractorBusy
from receipt_extractor.images import UnreadableImage, UnsupportedImageType, load_image
from receipt_extractor.schema import Receipt

logger = logging.getLogger(__name__)

MB = 1024 * 1024
# Room for the form's own headers around the file.
FORM_OVERHEAD_BYTES = 64 * 1024
# The extractor stops itself at the deadline and says why. This is how much longer to wait for
# that answer before giving up on it.
GRACE_S = 0.5

DESCRIPTION = """
Send a photo of a receipt, get structured JSON back: store, date, line items, totals and how it was paid.

- **Money is a string** with two decimals (`"3.49"`), never a float.
- **Unreadable fields are `null`.** The model is told not to guess.
- **Check `warnings`.** It lists anything that doesn't add up.
- **Errors** are always `{"detail": "..."}`, with a sentence you can show to a person.

One receipt is read at a time; requests that arrive meanwhile wait their turn.
"""


class Health(BaseModel):
    """Whether the service can read receipts right now, and what it's running."""

    status: Literal["loading", "ready", "error"] = Field(
        description="`loading` while the model loads, then `ready`, or `error` if it couldn't."
    )
    backend: str = Field(description="`local` (the model runs here) or `remote` (on a model server).")
    model: str = Field(description="The model in use.")
    device: str = Field(description="What it runs on, such as `cuda` or `cpu`. `auto` until the model has loaded.")
    error: str | None = Field(description="Why the model couldn't load, if it couldn't.")


class ErrorMessage(BaseModel):
    """The body of every error response."""

    detail: str = Field(description="What went wrong, in a sentence you can show to a person.")


_ERRORS = {
    413: "The file is too large.",
    415: "The file isn't a JPEG, PNG, WebP or HEIC photo.",
    422: "The photo can't be opened, no receipt could be read from it, or no file was sent.",
    500: "Something unexpected went wrong. The server's log has the details.",
    503: "The model is still loading, failed to load, is busy, or can't be reached. Try again later.",
    504: "Reading the receipt took longer than the server allows.",
}


class UploadLimitMiddleware:
    """Refuses an oversized upload as soon as it passes the limit, instead of receiving all of it.

    The endpoint can only check the size once the whole upload has been stored on disk.
    """

    def __init__(self, app: ASGIApp, max_bytes: int, detail: str) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.detail = detail

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_bytes:
                raise HTTPException(413, self.detail)
            return message

        await self.app(scope, limited_receive, send)


def create_app(settings: Settings, backend: Backend, *, load_in_background: bool = True) -> FastAPI:
    """Build the web app around a backend.

    Args:
        settings: Upload and time limits. The backend is already chosen, so those settings are ignored.
        backend: What runs the model. The app loads it on startup.
        load_in_background: Start answering while the model is still loading, with /health reporting
            progress. Set to False to finish loading first.
    """
    extractor = Extractor(backend, auto_crop=settings.auto_crop)
    too_large = f"File is larger than {settings.max_upload_mb} MB."

    def load_model() -> None:
        try:
            backend.load()
        except Exception as exc:
            # A ConfigError explains itself; anything else needs its traceback.
            logger.error("The model failed to load: %s", exc, exc_info=not isinstance(exc, ConfigError))
            app.state.load_error = str(exc)
            app.state.status = "error"
        else:
            app.state.status = "ready"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.status = "loading"
        app.state.load_error = None
        if load_in_background:
            threading.Thread(target=load_model, name="model-loader", daemon=True).start()
        else:
            load_model()
        yield

    app = FastAPI(title="Receipt Extractor", version=__version__, description=DESCRIPTION, lifespan=lifespan)
    app.add_middleware(
        UploadLimitMiddleware, max_bytes=settings.max_upload_mb * MB + FORM_OVERHEAD_BYTES, detail=too_large
    )

    @app.exception_handler(RequestValidationError)
    async def missing_file(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": 'Send the photo as a form upload in a field named "file".'}, status_code=422)

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health", response_model=Health, summary="Is the model ready?")
    def health() -> Health:
        """Check whether the model has loaded, and which model and device are in use.

        Always answers 200. Read `status`: a large model can take a few minutes to become `ready`.
        """
        return Health(
            status=app.state.status,
            backend=backend.name,
            model=backend.model,
            device=backend.device,
            error=app.state.load_error,
        )

    @app.post(
        "/receipts/extract",
        response_model=Receipt,
        response_description="What was read from the receipt.",
        responses={status: {"model": ErrorMessage, "description": text} for status, text in _ERRORS.items()},
        summary="Read a receipt photo",
    )
    async def extract_receipt(
        file: Annotated[UploadFile, File(description="A photo of one receipt: JPEG, PNG, WebP or HEIC.")],
    ) -> Receipt:
        """Upload a photo of one receipt and get its contents as JSON.

        For the best results, fill the frame with the receipt, keep it flat and in focus, and avoid shadows.

        A photo that isn't a receipt still returns 200, with `null` fields and `warnings` saying what
        couldn't be read. The photo is not stored.
        """
        limit = settings.max_upload_mb * MB
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, too_large)
        if not data:
            raise HTTPException(422, "The upload was empty.")
        try:
            # In a thread, because opening a large HEIC photo would hold up every other request.
            image = await asyncio.to_thread(load_image, data, file.content_type)
        except UnsupportedImageType:
            raise HTTPException(415, "Unsupported file type. Send a JPEG, PNG, WebP or HEIC photo.") from None
        except UnreadableImage:
            raise HTTPException(422, "Couldn't open that image.") from None

        if app.state.status == "loading":
            raise HTTPException(503, "The model is still loading. Try again in a minute.")
        if app.state.status == "error":
            raise HTTPException(503, f"The model failed to load: {app.state.load_error}")

        deadline = time.monotonic() + settings.extract_timeout_s
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(extractor.extract, image, deadline=deadline),
                timeout=settings.extract_timeout_s + GRACE_S,
            )
        except (TimeoutError, DeadlineExceeded):
            raise HTTPException(
                504, f"Reading the receipt took longer than {settings.extract_timeout_s:g} seconds."
            ) from None
        except ExtractorBusy:
            raise HTTPException(503, "Busy reading another receipt. Try again in a moment.") from None
        except BackendUnavailable as exc:
            raise HTTPException(503, str(exc)) from None
        except ReplyStuck:
            raise HTTPException(
                422,
                "The model got stuck repeating itself. The photo may be sideways or blurry: "
                "turn it upright or take a clearer one.",
            ) from None
        except ReplyCutOff:
            raise HTTPException(
                422,
                "The model's reply was cut off before it finished the receipt. Raise MAX_NEW_TOKENS and try again.",
            ) from None
        except ExtractionError:
            raise HTTPException(422, "Couldn't read a receipt from this image. Try a clearer photo.") from None
        except Exception:
            logger.exception("Unexpected error while reading a receipt")
            raise HTTPException(500, "Something went wrong while reading the receipt.") from None

    return app
