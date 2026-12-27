import pytest

from receipt_extractor.backends.hardware import ConfigError, resolve_device, resolve_quantization


def test_auto_prefers_cuda_then_mps_then_cpu():
    assert resolve_device("auto", True, True) == "cuda"
    assert resolve_device("auto", False, True) == "mps"
    assert resolve_device("auto", False, False) == "cpu"


def test_explicit_devices_are_kept_when_present():
    assert resolve_device("cpu", True, True) == "cpu"
    assert resolve_device("cuda", True, False) == "cuda"


def test_explicit_cuda_without_gpu_errors():
    with pytest.raises(ConfigError, match=r"DEVICE=cuda but no NVIDIA GPU is visible to PyTorch\."):
        resolve_device("cuda", False, False)


def test_explicit_mps_without_apple_gpu_errors():
    with pytest.raises(ConfigError, match="DEVICE=mps"):
        resolve_device("mps", True, False)


def test_quantization_defaults():
    assert resolve_quantization(None, "cuda") == "4bit"
    assert resolve_quantization(None, "cpu") == "none"
    assert resolve_quantization(None, "mps") == "none"
    assert resolve_quantization("none", "cuda") == "none"


def test_bitsandbytes_needs_cuda():
    with pytest.raises(
        ConfigError, match=r"QUANTIZATION=4bit needs DEVICE=cuda \(bitsandbytes only runs on NVIDIA GPUs\)\."
    ):
        resolve_quantization("4bit", "cpu")
