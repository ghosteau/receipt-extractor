"""Picks the device and compression for a local model. No PyTorch import here, so it is cheap to test."""


class ConfigError(Exception):
    """The settings ask for something this machine or account can't do."""


def resolve_device(requested: str, cuda_available: bool, mps_available: bool) -> str:
    """Turn the DEVICE setting into "cuda", "mps" or "cpu". "auto" prefers a GPU.

    Raises:
        ConfigError: That device isn't available here.
    """
    if requested == "auto":
        if cuda_available:
            return "cuda"
        return "mps" if mps_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise ConfigError("DEVICE=cuda but no NVIDIA GPU is visible to PyTorch.")
    if requested == "mps" and not mps_available:
        raise ConfigError("DEVICE=mps but no Apple GPU is visible to PyTorch.")
    return requested


def resolve_quantization(requested: str | None, device: str) -> str:
    """Turn the QUANTIZATION setting into "4bit", "8bit" or "none". By default, 4-bit on NVIDIA GPUs only.

    Raises:
        ConfigError: That device can't run a compressed model.
    """
    if requested is None:
        return "4bit" if device == "cuda" else "none"
    if requested in ("4bit", "8bit") and device != "cuda":
        raise ConfigError(
            f"QUANTIZATION={requested} needs DEVICE=cuda (bitsandbytes only runs on NVIDIA GPUs)."
        )
    return requested
