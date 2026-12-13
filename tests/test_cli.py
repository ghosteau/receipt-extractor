import json

import pytest

from receipt_extractor.__main__ import main
from receipt_extractor.backends import create_backend
from receipt_extractor.backends.local import LocalBackend
from receipt_extractor.backends.remote import RemoteBackend
from receipt_extractor.config import Settings
from tests.fakes import FakeBackend, image_bytes
from tests.test_config import ENV_NAMES


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_create_backend_remote():
    b = create_backend(Settings(_env_file=None, backend="remote", remote_base_url="http://s/v1",
                                remote_model="m", remote_api_key="k", max_new_tokens=512, extract_timeout_s=30))
    assert isinstance(b, RemoteBackend)
    assert (b.base_url, b.model, b.api_key, b.max_tokens, b.timeout) == ("http://s/v1", "m", "k", 512, 30.0)


def test_create_backend_local_defaults():
    b = create_backend(Settings(_env_file=None))
    assert isinstance(b, LocalBackend) and b.model == "meta-llama/Llama-3.2-11B-Vision-Instruct"
    assert (b.device, b.quantization, b.hf_token, b.max_new_tokens) == ("auto", None, None, 1536)


def test_create_backend_local_passes_settings():
    b = create_backend(Settings(_env_file=None, model_id="x/y", device="cpu", quantization="none", hf_token="t"))
    assert (b.model, b.device, b.quantization, b.hf_token) == ("x/y", "cpu", "none", "t")


def test_cli_extract_prints_json(monkeypatch, capsys, tmp_path):
    photo = tmp_path / "r.png"
    photo.write_bytes(image_bytes("PNG"))
    monkeypatch.setattr("receipt_extractor.__main__.create_backend", lambda s: FakeBackend())
    assert main(["extract", str(photo)]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == "3.17"


def test_cli_extract_missing_file(capsys):
    assert main(["extract", "nope.png"]) == 1
    assert "nope.png" in capsys.readouterr().err


def test_cli_extract_unreadable_model_output(monkeypatch, capsys, tmp_path):
    photo = tmp_path / "r.png"
    photo.write_bytes(image_bytes("PNG"))
    monkeypatch.setattr("receipt_extractor.__main__.create_backend", lambda s: FakeBackend(["nope"]))
    assert main(["extract", str(photo)]) == 1
    assert "Couldn't read a receipt" in capsys.readouterr().err
