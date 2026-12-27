"""Sends the receipt to a model server you run, over the OpenAI-compatible chat API."""

import base64
import io
import time

import httpx
from PIL import Image

from receipt_extractor.backends.base import BackendUnavailable, DeadlineExceeded, ReplyCutOff


class RemoteBackend:
    """Uses a vision model on any server with an OpenAI-compatible chat API.

    Ollama, llama.cpp, vLLM, LM Studio and Hugging Face Inference Endpoints all offer one. The
    photo is sent to that server, so point it only at one you trust with your receipts.

    Args:
        base_url: The API's address, usually ending in /v1, such as "http://localhost:11434/v1".
        model: The model's name on that server.
        api_key: Sent as a bearer token, if the server needs one.
        max_tokens: The longest reply to allow.
        timeout: Seconds to wait for a reply when `generate` gets no deadline.
        transport: Replaces the network connection in tests.
    """

    name = "remote"
    device = "remote"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        max_tokens: int = 4096,
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.transport = transport
        self._client: httpx.Client | None = None

    def load(self) -> None:
        """Prepare the connection. Doesn't contact the server, which may start later than this does."""
        self._connect()

    def _connect(self) -> httpx.Client:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._client = httpx.Client(headers=headers, timeout=self.timeout, transport=self.transport)
        return self._client

    def generate(self, image: Image.Image, prompt: str, *, deadline: float | None = None) -> str:
        """See `Backend.generate`. Sends the photo as a JPEG inside the request."""
        client = self._client or self._connect()
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=90)
        data_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        timeout = self.timeout
        if deadline is not None:
            timeout = max(0.001, min(timeout, deadline - time.monotonic()))
        try:
            response = client.post(f"{self.base_url}/chat/completions", json=payload, timeout=timeout)
        except (httpx.ReadTimeout, httpx.WriteTimeout):
            raise DeadlineExceeded(f"The model server at {self.base_url} took too long to answer.") from None
        except httpx.HTTPError:
            raise BackendUnavailable(f"Couldn't reach the model server at {self.base_url}.") from None
        if response.status_code in (401, 403):
            raise BackendUnavailable(f"The model server rejected the API key (HTTP {response.status_code}).")
        if not response.is_success:
            raise BackendUnavailable(f"The model server returned HTTP {response.status_code}.")
        try:
            choice = response.json()["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            text = finish_reason = None
        if finish_reason == "length":
            raise ReplyCutOff(f"The model's reply hit the limit of {self.max_tokens} tokens.")
        if not isinstance(text, str):
            raise BackendUnavailable("The model server's reply had no text.")
        return text
