import json
import time

import httpx
import pytest
from PIL import Image

from receipt_extractor.backends.base import BackendUnavailable, DeadlineExceeded, ReplyCutOff
from receipt_extractor.backends.remote import RemoteBackend

BASE = "http://server/v1/"
IMG = Image.new("RGB", (10, 10))
REPLY = {
    "id": "x",
    "object": "chat.completion",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"total": "3.17"}'}}
    ],
}


def backend_with(handler, api_key=None):
    backend = RemoteBackend(BASE, "vision-model", api_key, transport=httpx.MockTransport(handler))
    backend.load()
    return backend


def test_sends_openai_compatible_request():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=REPLY)

    backend_with(handler, api_key="k").generate(IMG, "PROMPT")
    req = seen[0]
    body = json.loads(req.content)
    assert req.method == "POST" and req.url == "http://server/v1/chat/completions"
    assert body["model"] == "vision-model" and body["temperature"] == 0 and body["max_tokens"] == 4096
    text_part, image_part = body["messages"][0]["content"]
    assert body["messages"][0]["role"] == "user"
    assert text_part == {"type": "text", "text": "PROMPT"}
    assert image_part["type"] == "image_url"
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert req.headers["Authorization"] == "Bearer k"


def test_no_auth_header_without_key():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=REPLY)

    backend_with(handler).generate(IMG, "PROMPT")
    assert "Authorization" not in seen[0].headers


def test_returns_message_text():
    assert backend_with(lambda r: httpx.Response(200, json=REPLY)).generate(IMG, "P") == '{"total": "3.17"}'


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (
            lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")),
            "Couldn't reach the model server at http://server/v1.",
        ),
        (lambda r: httpx.Response(401), "The model server rejected the API key (HTTP 401)."),
        (lambda r: httpx.Response(403), "The model server rejected the API key (HTTP 403)."),
        (lambda r: httpx.Response(500), "The model server returned HTTP 500."),
        (lambda r: httpx.Response(200, json={}), "The model server's reply had no text."),
        (lambda r: httpx.Response(200, text="not json"), "The model server's reply had no text."),
    ],
    ids=["connection-error", "401", "403", "500", "no-choices", "not-json"],
)
def test_failures_are_unavailable(handler, message):
    with pytest.raises(BackendUnavailable) as exc:
        backend_with(handler).generate(IMG, "P")
    assert str(exc.value) == message


def test_finish_reason_length_is_a_cut_off_reply():
    reply = {
        "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": '{"items": ['}}]
    }
    with pytest.raises(ReplyCutOff):
        backend_with(lambda r: httpx.Response(200, json=reply)).generate(IMG, "P")


def test_request_timeout_shrinks_to_the_deadline():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=REPLY)

    backend_with(handler).generate(IMG, "P", deadline=time.monotonic() + 5)
    assert 0 < seen[0].extensions["timeout"]["read"] <= 5


def test_slow_server_is_reported_as_too_slow_not_unreachable():
    def handler(request):
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(DeadlineExceeded) as exc:
        backend_with(handler).generate(IMG, "P")
    assert str(exc.value) == "The model server at http://server/v1 took too long to answer."
