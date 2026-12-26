"""The contract between the extractor and whatever runs the model.

A backend does one job: turn a photo plus a prompt into the model's text reply.
Prompting, parsing and checking the numbers all happen outside it, so adding a
new way to run a model means writing one class with the members of `Backend`.
"""

from typing import Protocol

from PIL import Image


class BackendUnavailable(Exception):
    """The model can't be reached or can't answer right now.

    The message is shown to API users as is, so keep it plain and free of secrets.
    """


class DeadlineExceeded(BackendUnavailable):
    """The model was still working when the time allowed for the request ran out."""


class ReplyCutOff(Exception):
    """The model hit its reply-length limit before finishing the receipt.

    Asking again would be cut off at the same place, so this is never retried.
    """


class ReplyStuck(ReplyCutOff):
    """The model kept repeating itself and was stopped. Usually the photo is sideways or blurry."""


class Backend(Protocol):
    """Something that can run a vision model.

    Attributes:
        name: Which kind of backend this is, such as "local" or "remote".
        model: The model it runs, such as a Hugging Face model ID.
        device: Where it runs, such as "cuda" or "cpu".
    """

    name: str
    model: str
    device: str

    def load(self) -> None:
        """Get ready to answer. Called once, before `generate`; may take minutes for a large model."""

    def generate(self, image: Image.Image, prompt: str, *, deadline: float | None = None) -> str:
        """Ask the model about one image.

        Args:
            image: The receipt photo, upright and in RGB.
            prompt: What to ask about it.
            deadline: When to give up, on the `time.monotonic()` clock. None means no limit.

        Returns:
            The model's reply, exactly as written.

        Raises:
            ReplyCutOff: The reply hit the length limit.
            ReplyStuck: The model kept repeating itself.
            DeadlineExceeded: The deadline passed first.
            BackendUnavailable: The model can't be reached or can't answer.
        """
