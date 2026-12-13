from fastapi.testclient import TestClient

from receipt_extractor.api import create_app
from receipt_extractor.backends.base import BackendUnavailable
from receipt_extractor.config import Settings
from tests.fakes import FakeBackend, image_bytes


def client_for(backend=None, *, background=False, **settings):
    app = create_app(Settings(_env_file=None, **settings), backend or FakeBackend(), load_in_background=background)
    return TestClient(app)


def post(client, data, content_type="image/png"):
    return client.post("/receipts/extract", files={"file": ("receipt", data, content_type)})


def test_health_reports_backend():
    with client_for() as client:
        assert client.get("/health").json() == {
            "status": "ready", "backend": "fake", "model": "fake-model", "device": "cpu", "error": None}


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
