"""Runs a Hugging Face vision model inside this process, on your own GPU or CPU.

PyTorch and transformers are imported inside the methods, so nothing heavy loads
unless this backend is actually used.
"""

from PIL import Image

from receipt_extractor.backends.base import BackendUnavailable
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


class LocalBackend:
    name = "local"

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        quantization: str | None = None,
        hf_token: str | None = None,
        max_new_tokens: int = 1536,
    ) -> None:
        self.model = model_id
        self.device = device
        self.quantization = quantization
        self.hf_token = hf_token or None
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None
        self._dtype = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        device = resolve_device(self.device, torch.cuda.is_available(), torch.backends.mps.is_available())
        quantization = resolve_quantization(self.quantization, device)
        dtype = torch.float16 if device == "mps" else torch.bfloat16

        # use_kernels=False: transformers 5 otherwise downloads and runs extra kernel code from the
        # Hub at load time, which we don't want to trust implicitly (and which needs Triton, absent on Windows).
        options: dict = {"dtype": dtype, "device_map": device, "token": self.hf_token, "use_kernels": False}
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
        model.eval()
        self._processor, self._model, self._dtype = processor, model, dtype
        self.device = device

    def generate(self, image: Image.Image, prompt: str) -> str:
        if self._model is None or self._processor is None:
            raise BackendUnavailable("The model isn't loaded.")
        import torch

        messages = [
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
        ]
        inputs = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self._model.device, dtype=self._dtype)
        with torch.inference_mode():
            output = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self._processor.decode(new_tokens, skip_special_tokens=True)

    def unload(self) -> None:
        """Free the model's memory, so another model can load in the same process."""
        import gc

        import torch

        self._model = None
        self._processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
