"""What every compute backend provides."""

from typing import Protocol

from PIL import Image


class BackendUnavailable(Exception):
    """The model can't be reached or can't answer right now."""


class Backend(Protocol):
    name: str
    model: str
    device: str

    def load(self) -> None:
        """Get ready to answer; may take minutes for a large local model."""

    def generate(self, image: Image.Image, prompt: str) -> str:
        """Return the model's text reply to the prompt about the image."""
