import time
from types import SimpleNamespace

import pytest
from PIL import Image

transformers = pytest.importorskip("transformers")
httpx2 = pytest.importorskip("httpx2")

from huggingface_hub.errors import GatedRepoError  # noqa: E402

from receipt_extractor.backends.base import BackendUnavailable, ReplyCutOff  # noqa: E402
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


torch = pytest.importorskip("torch")


class FakeBatch(dict):
    def to(self, *args, **kwargs):
        return self


class FakeProcessor:
    def __init__(self, image_processor=None):
        self.image_processor = image_processor if image_processor is not None else SimpleNamespace()

    def apply_chat_template(self, messages, **kwargs):
        return FakeBatch(input_ids=torch.zeros((1, 4), dtype=torch.long))

    def decode(self, tokens, skip_special_tokens=True):
        return f"{len(tokens)} new tokens"


class FakeTorchModel:
    device = torch.device("cpu")

    def __init__(self, new_tokens=2, error=None):
        self.new_tokens, self.error, self.kwargs = new_tokens, error, {}

    def eval(self):
        return self

    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return torch.zeros((1, input_ids.shape[1] + self.new_tokens), dtype=torch.long)


def loaded(monkeypatch, model, processor=None, **backend_kwargs):
    processor = processor if processor is not None else FakeProcessor()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: processor)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **k: model)
    backend = LocalBackend("x/y", device="cpu", **backend_kwargs)
    backend.load()
    return backend


IMG = Image.new("RGB", (10, 10))


def test_reply_under_the_token_limit_is_returned(monkeypatch):
    assert loaded(monkeypatch, FakeTorchModel(new_tokens=2), max_new_tokens=3).generate(IMG, "P") == "2 new tokens"


def test_reply_that_hits_the_token_limit_is_cut_off(monkeypatch):
    backend = loaded(monkeypatch, FakeTorchModel(new_tokens=3), max_new_tokens=3)
    with pytest.raises(ReplyCutOff):
        backend.generate(IMG, "P")


def test_gpu_out_of_memory_is_unavailable(monkeypatch):
    backend = loaded(monkeypatch, FakeTorchModel(error=torch.cuda.OutOfMemoryError("CUDA out of memory")))
    with pytest.raises(BackendUnavailable, match="ran out of memory"):
        backend.generate(IMG, "P")


def test_generation_is_told_to_stop_at_the_deadline(monkeypatch):
    model = FakeTorchModel()
    backend = loaded(monkeypatch, model)
    ids = torch.zeros((1, 4), dtype=torch.long)
    backend.generate(IMG, "P", deadline=time.monotonic() + 60)
    assert not model.kwargs["stopping_criteria"][0](ids, None).any()
    with pytest.raises(BackendUnavailable):
        backend.generate(IMG, "P", deadline=time.monotonic() - 1)
    assert model.kwargs["stopping_criteria"][0](ids, None).all()


def test_processors_that_can_read_tall_images_in_sections_are_told_to(monkeypatch):
    image_processor = SimpleNamespace(do_pan_and_scan=None)
    loaded(monkeypatch, FakeTorchModel(), FakeProcessor(image_processor))
    assert image_processor.do_pan_and_scan is True


def test_processors_without_sections_are_left_alone(monkeypatch):
    image_processor = SimpleNamespace()
    loaded(monkeypatch, FakeTorchModel(), FakeProcessor(image_processor))
    assert not hasattr(image_processor, "do_pan_and_scan")
