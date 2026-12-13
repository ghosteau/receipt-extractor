import pytest

transformers = pytest.importorskip("transformers")
httpx2 = pytest.importorskip("httpx2")

from huggingface_hub.errors import GatedRepoError  # noqa: E402

from receipt_extractor.backends.hardware import ConfigError  # noqa: E402
from receipt_extractor.backends.local import LocalBackend  # noqa: E402


def gated_error():
    request = httpx2.Request("GET", "https://huggingface.co/meta-llama/X/resolve/main/config.json")
    return GatedRepoError("Access to model meta-llama/X is restricted.", response=httpx2.Response(401, request=request))


def raise_(exc):
    def raiser(*args, **kwargs):
        raise exc

    return raiser


def assert_explains_license(backend):
    with pytest.raises(ConfigError) as exc:
        backend.load()
    assert "https://huggingface.co/meta-llama/X" in str(exc.value) and "HF_TOKEN" in str(exc.value)


def test_gated_model_error_explains_license(monkeypatch):
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", raise_(gated_error()))
    assert_explains_license(LocalBackend("meta-llama/X", device="cpu"))


def test_gated_error_wrapped_by_transformers_still_explains_license(monkeypatch):
    try:
        try:
            raise gated_error()
        except GatedRepoError as inner:
            raise OSError("You are trying to access a gated repo.") from inner
    except OSError as wrapped:
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", raise_(wrapped))
    assert_explains_license(LocalBackend("meta-llama/X", device="cpu"))


def test_device_reports_requested_value_until_loaded():
    assert LocalBackend("x/y", device="auto").device == "auto"
    assert LocalBackend("x/y").model == "x/y"


def test_load_turns_off_hub_kernels(monkeypatch):
    """transformers 5 downloads and runs extra kernel code from the Hub unless told not to;
    on Windows that code needs Triton and crashes the load."""
    seen = {}

    class FakeModel:
        def eval(self):
            return self

    def fake_model_from_pretrained(model_id, **kwargs):
        seen.update(kwargs)
        return FakeModel()

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", fake_model_from_pretrained)
    backend = LocalBackend("x/y", device="cpu")
    backend.load()
    assert seen["use_kernels"] is False
    assert backend.device == "cpu"
