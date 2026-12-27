"""Runs a Hugging Face vision model inside this process, on your own GPU or CPU.

PyTorch and transformers are imported inside the methods, so nothing heavy loads
unless this backend is actually used.
"""

import contextlib
import time
from typing import Any

from PIL import Image

from receipt_extractor.backends.base import BackendUnavailable, DeadlineExceeded, ReplyCutOff, ReplyStuck
from receipt_extractor.backends.hardware import ConfigError, resolve_device, resolve_quantization


def _is_access_error(exc: BaseException) -> bool:
    """True if a gated or missing Hugging Face repo is anywhere in the exception chain."""
    from huggingface_hub.errors import RepositoryNotFoundError

    current: BaseException | None = exc
    for _ in range(10):
        if current is None:
            return False
        if isinstance(current, RepositoryNotFoundError):
            return True
        current = current.__cause__ or current.__context__
    return False


# A model that can't make out a photo may write the same thing over and over until it runs out of room.
# People do buy many of one thing, so only a long run of exact repeats counts as stuck.
STUCK_REPEATS = 30
STUCK_MIN_TOKENS = 300
LONGEST_REPEAT = 120  # tokens; one item takes about 45


def _is_stuck(tokens: list[int]) -> bool:
    """True if the reply ends in the same few tokens repeated many times."""
    for length in range(1, LONGEST_REPEAT + 1):
        run = max(length * STUCK_REPEATS, STUCK_MIN_TOKENS)
        if len(tokens) < run:
            return False
        tail = tokens[-run:]
        if tail[length:] == tail[:-length]:
            return True
    return False


def _stop_early(prompt_length: int, deadline: float | None) -> Any:
    """Make the model stop once the deadline passes or it gets stuck, instead of holding the GPU."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopEarly(StoppingCriteria):  # type: ignore[misc]  # transformers isn't type-checked here
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            stop = deadline is not None and time.monotonic() >= deadline
            written = input_ids.shape[1] - prompt_length
            if not stop and written % 50 == 0:  # often enough, without slowing down every token
                stop = _is_stuck(input_ids[0, prompt_length:].tolist())
            return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([StopEarly()])


def _prepare_gpu() -> None:
    """Keep attention from needing gigabytes it doesn't have to, and make running out of memory an error."""
    import torch
    from transformers.integrations import sdpa_attention

    # Llama, Gemma and Granite share keys between attention heads. transformers hands that sharing to
    # PyTorch, but only PyTorch's "flash" method supports it, and PyTorch for Windows is built without
    # flash. It then silently falls back to a method whose memory grows with the square of the input:
    # over 6 GB for one receipt photo. Declining the shortcut gets the efficient method instead, and
    # the same answer.
    if not torch.backends.cuda.is_flash_attention_available() and hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False

    # Without a cap, Windows quietly continues in ordinary memory when the GPU's is full, and a
    # 30-second receipt takes many minutes. PyTorch treats exactly 1.0 as no cap.
    torch.cuda.set_per_process_memory_fraction(0.99)


class LocalBackend:
    """Runs a Hugging Face vision model on this machine.

    Works with any model that transformers can load as "image-text-to-text" and that has a chat
    template. Models that need custom code from the Hub are refused by transformers.

    Args:
        model_id: The model's name on Hugging Face, such as "google/gemma-4-12B-it", or a local folder.
        device: "auto", "cuda", "cpu" or "mps" (Apple). "auto" takes the first GPU it finds.
        quantization: "4bit" or "8bit" to shrink the model to fit the GPU, or "none". By default,
            4-bit on an NVIDIA GPU and none elsewhere.
        hf_token: Only for gated models, and only if you haven't run `hf auth login`.
        max_new_tokens: The longest reply to allow. A long grocery receipt can need over 3000 tokens.
    """

    name = "local"

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        quantization: str | None = None,
        hf_token: str | None = None,
        max_new_tokens: int = 4096,
    ) -> None:
        self.model = model_id
        self.device = device
        self.quantization = quantization
        self.hf_token = hf_token or None
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._processor: Any = None
        self._dtype: Any = None

    def load(self) -> None:
        """Load the model into memory, downloading it first if this is the first run.

        Raises:
            ConfigError: The device or quantization isn't possible here, or the model is gated
                and this account has no access. The message says what to do.
        """
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        device = resolve_device(self.device, torch.cuda.is_available(), torch.backends.mps.is_available())
        quantization = resolve_quantization(self.quantization, device)
        dtype = torch.float16 if device == "mps" else torch.bfloat16
        if device == "cuda":
            _prepare_gpu()

        # use_kernels=False: transformers 5 otherwise downloads and runs extra kernel code from the
        # Hub at load time, which we don't want to trust implicitly (and which needs Triton, absent on Windows).
        options: dict[str, Any] = {"dtype": dtype, "device_map": device, "token": self.hf_token, "use_kernels": False}
        if quantization == "4bit":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
        elif quantization == "8bit":
            options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        try:
            processor = AutoProcessor.from_pretrained(self.model, token=self.hf_token)
            model = AutoModelForImageTextToText.from_pretrained(self.model, **options)
        except Exception as exc:
            if _is_access_error(exc):
                raise ConfigError(
                    f"No access to {self.model}. Accept the license at https://huggingface.co/{self.model} "
                    "and set HF_TOKEN (or run `hf auth login`)."
                ) from exc
            raise
        # Gemma 3 squashes the whole photo into one square unless told to also look at it in
        # sections, which makes a tall receipt unreadable. Other processors lack this switch.
        image_processor: Any = getattr(processor, "image_processor", None)
        if hasattr(image_processor, "do_pan_and_scan"):
            image_processor.do_pan_and_scan = True
        # Gemma 4 has a detail setting instead: 1120 is its finest, which Google recommends for reading text.
        if hasattr(image_processor, "max_soft_tokens"):
            image_processor.max_soft_tokens = 1120
        model.eval()
        self._processor, self._model, self._dtype = processor, model, dtype
        self.device = device

    def generate(self, image: Image.Image, prompt: str, *, deadline: float | None = None) -> str:
        """See `Backend.generate`. Always picks the likeliest word, so the same photo gives the same reply."""
        if self._model is None or self._processor is None:
            raise BackendUnavailable("The model isn't loaded.")
        import torch

        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inputs = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self._model.device, dtype=self._dtype)
        prompt_length = inputs["input_ids"].shape[1]
        options: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "stopping_criteria": _stop_early(prompt_length, deadline),
        }
        try:
            with torch.inference_mode():
                output = self._model.generate(**inputs, **options)
        except RuntimeError as exc:
            # PyTorch has its own error for a full GPU, but passes on the driver's as a plain RuntimeError.
            if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            with contextlib.suppress(RuntimeError):
                torch.cuda.empty_cache()
            raise BackendUnavailable(
                "The GPU ran out of memory. Close other programs using it, or choose a smaller model."
            ) from None
        new_tokens = output[0, prompt_length:]
        if _is_stuck(new_tokens.tolist()):
            raise ReplyStuck("The model got stuck repeating itself.")
        if deadline is not None and time.monotonic() >= deadline:
            raise DeadlineExceeded("The model ran out of time reading this receipt.")
        if len(new_tokens) >= self.max_new_tokens:
            raise ReplyCutOff(f"The model's reply hit the limit of {self.max_new_tokens} tokens.")
        reply: str = self._processor.decode(new_tokens, skip_special_tokens=True)
        return reply

    def unload(self) -> None:
        """Free the model's memory, so another model can load in the same process."""
        import gc

        import torch

        self._model = None
        self._processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
