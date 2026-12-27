import time
from types import SimpleNamespace

import pytest
from PIL import Image

transformers = pytest.importorskip("transformers")
httpx2 = pytest.importorskip("httpx2")

from huggingface_hub.errors import GatedRepoError  # noqa: E402

from receipt_extractor.backends.base import BackendUnavailable, ReplyCutOff, ReplyStuck  # noqa: E402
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


ONE_ITEM = list(range(100, 145))  # an item takes about 45 tokens


class FakeModelThatWrites(FakeTorchModel):
    """Writes the given tokens in steps, and stops when told to, like the real thing."""

    def __init__(self, tokens):
        super().__init__()
        self.tokens = tokens

    def generate(self, input_ids, stopping_criteria=(), **kwargs):
        for end in range(1, len(self.tokens) + 1):
            ids = torch.cat([input_ids, torch.tensor([self.tokens[:end]])], dim=1)
            if any(bool(stop(ids, None).all()) for stop in stopping_criteria):
                break
        self.written = end
        return ids


def test_a_model_stuck_on_one_item_is_stopped_early(monkeypatch):
    """Given a sideways photo, Gemma wrote the same made-up item for six minutes."""
    model = FakeModelThatWrites([1, 2, 3] + ONE_ITEM * 90)
    with pytest.raises(ReplyStuck):
        loaded(monkeypatch, model, max_new_tokens=9000).generate(IMG, "P")
    assert model.written < 1600


def test_a_model_stuck_on_one_character_is_stopped_early(monkeypatch):
    model = FakeModelThatWrites([1, 2, 3] + [7] * 4000)
    with pytest.raises(ReplyStuck):
        loaded(monkeypatch, model, max_new_tokens=9000).generate(IMG, "P")
    assert model.written < 500


def test_buying_twenty_of_the_same_thing_is_not_stuck(monkeypatch):
    model = FakeModelThatWrites([1, 2, 3] + ONE_ITEM * 20 + [4, 5])
    assert loaded(monkeypatch, model, max_new_tokens=9000).generate(IMG, "P") == "905 new tokens"


@pytest.mark.parametrize(
    "error",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory"),
        # What PyTorch raised when another program had used up the computer's memory.
        RuntimeError("CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation' in https://docs.nvidia.com"),
    ],
)
def test_out_of_memory_is_unavailable(monkeypatch, error):
    backend = loaded(monkeypatch, FakeTorchModel(error=error))
    with pytest.raises(BackendUnavailable, match="ran out of memory"):
        backend.generate(IMG, "P")


def test_cleaning_up_after_running_out_of_memory_cannot_hide_the_reason(monkeypatch):
    backend = loaded(monkeypatch, FakeTorchModel(error=torch.cuda.OutOfMemoryError("CUDA out of memory")))
    monkeypatch.setattr(torch.cuda, "empty_cache", raise_(RuntimeError("CUDA error: out of memory")))
    with pytest.raises(BackendUnavailable, match="ran out of memory"):
        backend.generate(IMG, "P")


def test_other_model_errors_are_not_blamed_on_memory(monkeypatch):
    backend = loaded(monkeypatch, FakeTorchModel(error=RuntimeError("shape mismatch")))
    with pytest.raises(RuntimeError, match="shape mismatch"):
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


def load_on_pretend_gpu(monkeypatch, *, flash: bool) -> dict:
    """Load a fake model as if on an NVIDIA GPU, then run one attention step the way Llama, Gemma
    and Granite do. Returns what transformers passed to PyTorch, and the two ways of computing it."""
    from transformers.integrations import sdpa_attention

    # Put transformers back as it was after the test.
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", sdpa_attention.use_gqa_in_sdpa)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda fraction: None)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: flash)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: FakeProcessor())
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **k: FakeTorchModel())

    # 4 heads that share 2 sets of keys: "grouped-query attention".
    module = SimpleNamespace(num_key_value_groups=2, is_causal=True)
    query, keys = torch.randn(1, 4, 6, 8), torch.randn(1, 2, 6, 8)
    before, _ = sdpa_attention.sdpa_attention_forward(module, query, keys, keys, None)

    LocalBackend("x/y", device="cuda", quantization="none").load()

    passed = {}
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(*args, **kwargs):
        passed.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    after, _ = sdpa_attention.sdpa_attention_forward(module, query, keys, keys, None)
    return {"passed": passed, "before": before, "after": after}


def test_without_flash_attention_the_memory_hungry_fallback_is_avoided(monkeypatch):
    result = load_on_pretend_gpu(monkeypatch, flash=False)
    assert not result["passed"].get("enable_gqa")
    assert torch.allclose(result["before"], result["after"], atol=1e-5)


def test_with_flash_attention_transformers_is_left_alone(monkeypatch):
    assert load_on_pretend_gpu(monkeypatch, flash=True)["passed"]["enable_gqa"] is True


def test_gpu_memory_is_capped_so_running_out_is_an_error_not_a_crawl(monkeypatch):
    caps = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", caps.append)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: FakeProcessor())
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **k: FakeTorchModel())
    LocalBackend("x/y", device="cuda", quantization="none").load()
    # PyTorch treats exactly 1.0 as "no cap".
    assert len(caps) == 1 and 0.9 < caps[0] < 1


def test_processors_with_adjustable_detail_are_set_to_the_finest(monkeypatch):
    """Gemma 4 looks at a photo in 280 pieces by default, too coarse for a long receipt."""
    image_processor = SimpleNamespace(max_soft_tokens=280)
    loaded(monkeypatch, FakeTorchModel(), FakeProcessor(image_processor))
    assert image_processor.max_soft_tokens == 1120
