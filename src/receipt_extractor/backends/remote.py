"""Sends the receipt to a model server you run, over the OpenAI-compatible chat API."""

import base64
import io

import httpx
from PIL import Image

from receipt_extractor.backends.base import BackendUnavailable


class RemoteBackend:
    name = "remote"
    device = "remote"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        max_tokens: int = 1536,
        timeout: float = 180.0,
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
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._client = httpx.Client(headers=headers, timeout=self.timeout, transport=self.transport)

    def generate(self, image: Image.Image, prompt: str) -> str:
        if self._client is None:
            self.load()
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
        try:
            response = self._client.post(f"{self.base_url}/chat/completions", json=payload)
        except httpx.HTTPError:
            raise BackendUnavailable(f"Couldn't reach the model server at {self.base_url}.") from None
        if response.status_code in (401, 403):
            raise BackendUnavailable(f"The model server rejected the API key (HTTP {response.status_code}).")
        if not response.is_success:
            raise BackendUnavailable(f"The model server returned HTTP {response.status_code}.")
        try:
            text = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            text = None
        if not isinstance(text, str):
            raise BackendUnavailable("The model server's reply had no text.")
        return text
