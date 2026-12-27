import asyncio
import io
import threading
import time

import httpx
from fastapi.testclient import TestClient

from receipt_extractor.api import create_app
from receipt_extractor.backends.base import BackendUnavailable, DeadlineExceeded, ReplyCutOff, ReplyStuck
from receipt_extractor.config import Settings
from receipt_extractor.extractor import Extractor, ExtractorBusy
from receipt_extractor.images import load_image
from tests.fakes import SAMPLE_OUTPUT, FakeBackend, image_bytes, photo, receipt


def client_for(backend=None, *, background=False, **settings):
    app = create_app(Settings(_env_file=None, **settings), backend or FakeBackend(), load_in_background=background)
    return TestClient(app)


def post(client, data, content_type="image/png"):
    return client.post("/receipts/extract", files={"file": ("receipt", data, content_type)})


def test_health_reports_backend():
    with client_for() as client:
        assert client.get("/health").json() == {
            "status": "ready",
            "backend": "fake",
            "model": "fake-model",
            "device": "cpu",
            "error": None,
        }


def test_extract_returns_receipt_json():
    with client_for() as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == "3.17" and body["payment"]["card_last4"] == "4821"
    assert body["items"][0]["quantity"] == 1 and body["warnings"] == []


def test_too_large_is_413():
    with client_for(max_upload_mb=1) as client:
        response = post(client, b"\0" * (1024 * 1024 + 1))
    assert response.status_code == 413
    assert response.json()["detail"] == "File is larger than 1 MB."


def test_empty_upload_is_422():
    with client_for() as client:
        response = post(client, b"")
    assert response.status_code == 422 and response.json()["detail"] == "The upload was empty."


def test_unsupported_type_is_415():
    with client_for() as client:
        response = post(client, image_bytes("GIF"), "image/gif")
    assert response.status_code == 415
    assert response.json()["detail"] == "Unsupported file type. Send a JPEG, PNG, WebP or HEIC photo."


def test_undecodable_is_422():
    with client_for() as client:
        response = post(client, b"junk", "image/jpeg")
    assert response.status_code == 422 and response.json()["detail"] == "Couldn't open that image."


def test_still_loading_is_503():
    with client_for(FakeBackend(load_delay=5), background=True) as client:
        assert client.get("/health").json()["status"] == "loading"
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 503
    assert response.json()["detail"] == "The model is still loading. Try again in a minute."


def test_failed_load_is_503_and_health_shows_error():
    with client_for(FakeBackend(load_error=RuntimeError("no GPU"))) as client:
        health = client.get("/health").json()
        response = post(client, image_bytes("PNG"))
    assert health["status"] == "error" and health["error"] == "no GPU"
    assert response.status_code == 503 and response.json()["detail"] == "The model failed to load: no GPU"


def test_timeout_is_504():
    with client_for(FakeBackend(delay=1), extract_timeout_s=0.1) as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 504
    assert response.json()["detail"] == "Reading the receipt took longer than 0.1 seconds."


def test_backend_unavailable_is_503():
    message = "Couldn't reach the model server at http://x."
    with client_for(FakeBackend(generate_error=BackendUnavailable(message))) as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 503 and response.json()["detail"] == message


def test_unreadable_model_output_is_422():
    with client_for(FakeBackend(["nope"])) as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 422
    assert response.json()["detail"] == "Couldn't read a receipt from this image. Try a clearer photo."


def test_cut_off_reply_is_422():
    with client_for(FakeBackend(generate_error=ReplyCutOff("cut off"))) as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "The model's reply was cut off before it finished the receipt. Raise MAX_NEW_TOKENS and try again."
    )


def test_stuck_model_is_422_and_says_to_check_the_photo():
    with client_for(FakeBackend(generate_error=ReplyStuck("stuck"))) as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "The model got stuck repeating itself. The photo may be sideways or blurry: "
        "turn it upright or take a clearer one."
    )


def test_busy_is_503(monkeypatch):
    def busy(self, image, deadline=None):
        raise ExtractorBusy("busy")

    monkeypatch.setattr(Extractor, "extract", busy)
    with client_for() as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 503
    assert response.json()["detail"] == "Busy reading another receipt. Try again in a moment."


def test_unexpected_error_is_a_plain_500():
    with client_for(FakeBackend(generate_error=RuntimeError("boom"))) as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 500
    assert response.json()["detail"] == "Something went wrong while reading the receipt."


def test_extraction_gets_a_deadline_from_the_timeout():
    backend = FakeBackend()
    with client_for(backend, extract_timeout_s=30) as client:
        before = time.monotonic()
        post(client, image_bytes("PNG"))
    assert before + 29 < backend.deadlines[0] <= time.monotonic() + 30


def test_running_out_of_time_inside_the_backend_is_504():
    with client_for(FakeBackend(generate_error=DeadlineExceeded("The model ran out of time."))) as client:
        response = post(client, image_bytes("PNG"))
    assert response.status_code == 504 and "took longer than" in response.json()["detail"]


def test_huge_upload_is_refused_without_reading_all_of_it():
    sent = 0

    async def endless_file():
        nonlocal sent
        yield (
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="r.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
        )
        for _ in range(100):
            sent += 1
            yield b"\0" * 1024 * 1024

    async def run():
        app = create_app(Settings(_env_file=None, max_upload_mb=1), FakeBackend(), load_in_background=False)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post(
                "/receipts/extract", content=endless_file(), headers={"Content-Type": "multipart/form-data; boundary=b"}
            )

    response = asyncio.run(run())
    assert response.status_code == 413 and response.json()["detail"] == "File is larger than 1 MB."
    assert sent < 5


def test_decoding_a_photo_does_not_block_other_requests(monkeypatch):
    threads = []

    def spy(data, content_type=None):
        threads.append(threading.current_thread())
        return load_image(data, content_type)

    monkeypatch.setattr("receipt_extractor.api.load_image", spy)
    loop_threads = []
    app = create_app(Settings(_env_file=None), FakeBackend(), load_in_background=False)

    @app.get("/loop-thread")
    async def loop_thread():
        loop_threads.append(threading.current_thread())

    with TestClient(app) as client:
        client.get("/loop-thread")
        post(client, image_bytes("PNG"))
    assert threads[0] is not loop_threads[0]


def test_failed_load_is_logged(caplog):
    with client_for(FakeBackend(load_error=RuntimeError("no GPU"))):
        pass
    assert "no GPU" in caplog.text


def test_docs_describe_every_response_field():
    """People build against /docs, so a field without a description is a gap in the API."""
    with client_for() as client:
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
    for name in ("Receipt", "Merchant", "Item", "Payment", "Health", "ErrorMessage"):
        for field, details in schemas[name]["properties"].items():
            assert details.get("description"), f"{name}.{field} has no description"


def test_docs_list_every_error_status():
    with client_for() as client:
        responses = client.get("/openapi.json").json()["paths"]["/receipts/extract"]["post"]["responses"]
    assert set(responses) == {"200", "413", "415", "422", "500", "503", "504"}


def test_missing_file_field_gets_the_same_error_shape_as_everything_else():
    with client_for() as client:
        response = client.post("/receipts/extract", files={"photo": ("r.png", image_bytes("PNG"), "image/png")})
    assert response.status_code == 422
    assert response.json()["detail"] == 'Send the photo as a form upload in a field named "file".'


def test_opening_the_bare_address_leads_to_the_docs():
    with client_for() as client:
        response = client.get("/", follow_redirects=False)
        assert response.status_code == 307 and response.headers["location"] == "/docs"
        assert "/" not in client.get("/openapi.json").json()["paths"]


def table_photo_bytes(sideways=False):
    paper = receipt((400, 1000))
    scene, _ = photo(paper.rotate(90, expand=True), at=(200, 500)) if sideways else photo(paper)
    buffer = io.BytesIO()
    scene.save(buffer, format="PNG")
    return buffer.getvalue()


def test_photos_are_cropped_unless_turned_off():
    for auto_crop in (True, False):
        backend = FakeBackend()
        with client_for(backend, auto_crop=auto_crop) as client:
            assert post(client, table_photo_bytes()).status_code == 200
        assert (backend.images[0].width < 520) is auto_crop


def test_a_sideways_photo_the_model_cannot_place_comes_back_with_a_warning():
    with client_for(FakeBackend(["left", "left", SAMPLE_OUTPUT])) as client:
        body = post(client, table_photo_bytes(sideways=True)).json()
    assert body["total"] == "3.17"
    assert body["warnings"] == ["The photo looks sideways, so this may be wrong. Turn it upright and try again."]


def test_docs_show_the_package_version(monkeypatch):
    monkeypatch.setattr("receipt_extractor.api.__version__", "9.8.7")
    with client_for() as client:
        assert client.get("/openapi.json").json()["info"]["version"] == "9.8.7"
