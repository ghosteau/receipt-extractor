"""The HTTP API: upload a receipt photo, get receipt JSON back."""

import asyncio
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from receipt_extractor.backends.base import Backend, BackendUnavailable
from receipt_extractor.config import Settings
from receipt_extractor.extractor import ExtractionError, Extractor
from receipt_extractor.images import UnreadableImage, UnsupportedImageType, load_image
from receipt_extractor.schema import Receipt


class Health(BaseModel):
    status: Literal["loading", "ready", "error"]
    backend: str
    model: str
    device: str
    error: str | None


def create_app(settings: Settings, backend: Backend, *, load_in_background: bool = True) -> FastAPI:
    extractor = Extractor(backend)

    def load_model() -> None:
        try:
            backend.load()
        except Exception as exc:
            app.state.load_error = str(exc)
            app.state.status = "error"
        else:
            app.state.status = "ready"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.status = "loading"
        app.state.load_error = None
        if load_in_background:
            threading.Thread(target=load_model, name="model-loader", daemon=True).start()
        else:
            load_model()
        yield

    app = FastAPI(
        title="Receipt Extractor",
        description="Upload a receipt photo and get structured JSON back.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=Health)
    def health() -> Health:
        return Health(
            status=app.state.status,
            backend=backend.name,
            model=backend.model,
            device=backend.device,
            error=app.state.load_error,
        )

    @app.post("/receipts/extract", response_model=Receipt)
    async def extract_receipt(file: UploadFile) -> Receipt:
        limit = settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        if not data:
            raise HTTPException(422, "The upload was empty.")
        try:
            image = load_image(data, file.content_type)
        except UnsupportedImageType:
            raise HTTPException(415, "Unsupported file type. Send a JPEG, PNG, WebP or HEIC photo.") from None
        except UnreadableImage:
            raise HTTPException(422, "Couldn't open that image.") from None

        if app.state.status == "loading":
            raise HTTPException(503, "The model is still loading. Try again in a minute.")
        if app.state.status == "error":
            raise HTTPException(503, f"The model failed to load: {app.state.load_error}")

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(extractor.extract, image), timeout=settings.extract_timeout_s
            )
        except TimeoutError:
            raise HTTPException(
                504, f"Reading the receipt took longer than {settings.extract_timeout_s:g} seconds."
            ) from None
        except BackendUnavailable as exc:
            raise HTTPException(503, str(exc)) from None
        except ExtractionError:
            raise HTTPException(422, "Couldn't read a receipt from this image. Try a clearer photo.") from None

    return app
