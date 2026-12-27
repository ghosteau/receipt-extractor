import io
import json

import pytest

from receipt_extractor.__main__ import main
from receipt_extractor.backends import create_backend
from receipt_extractor.backends.hardware import ConfigError
from receipt_extractor.backends.local import LocalBackend
from receipt_extractor.backends.remote import RemoteBackend
from receipt_extractor.config import Settings
from tests.fakes import SAMPLE_OUTPUT, FakeBackend, image_bytes
from tests.test_config import ENV_NAMES


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_create_backend_remote():
    b = create_backend(
        Settings(
            _env_file=None,
            backend="remote",
            remote_base_url="http://s/v1",
            remote_model="m",
            remote_api_key="k",
            max_new_tokens=512,
            extract_timeout_s=30,
        )
    )
    assert isinstance(b, RemoteBackend)
    assert (b.base_url, b.model, b.api_key, b.max_tokens, b.timeout) == ("http://s/v1", "m", "k", 512, 30.0)


def test_create_backend_local_defaults():
    b = create_backend(Settings(_env_file=None))
    assert isinstance(b, LocalBackend) and b.model == "google/gemma-4-12B-it"
    assert (b.device, b.quantization, b.hf_token, b.max_new_tokens) == ("auto", None, None, 4096)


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


def test_cli_extract_cut_off_reply(monkeypatch, capsys, tmp_path):
    from receipt_extractor.backends.base import ReplyCutOff

    photo = tmp_path / "r.png"
    photo.write_bytes(image_bytes("PNG"))
    monkeypatch.setattr(
        "receipt_extractor.__main__.create_backend", lambda s: FakeBackend(generate_error=ReplyCutOff("cut off"))
    )
    assert main(["extract", str(photo)]) == 1
    assert "cut off" in capsys.readouterr().err


def test_cli_extract_stuck_model_says_to_check_the_photo(monkeypatch, capsys, tmp_path):
    from receipt_extractor.backends.base import ReplyStuck

    photo = tmp_path / "r.png"
    photo.write_bytes(image_bytes("PNG"))
    monkeypatch.setattr(
        "receipt_extractor.__main__.create_backend", lambda s: FakeBackend(generate_error=ReplyStuck("stuck"))
    )
    assert main(["extract", str(photo)]) == 1
    assert "sideways" in capsys.readouterr().err


def test_cli_explains_a_config_problem_without_a_traceback(monkeypatch, capsys, tmp_path):
    photo = tmp_path / "r.png"
    photo.write_bytes(image_bytes("PNG"))
    monkeypatch.setattr(
        "receipt_extractor.__main__.create_backend",
        lambda s: FakeBackend(load_error=ConfigError("DEVICE=cuda but no NVIDIA GPU is visible.")),
    )
    assert main(["extract", str(photo)]) == 1
    assert capsys.readouterr().err == "DEVICE=cuda but no NVIDIA GPU is visible.\n"


def test_cli_explains_bad_settings_without_a_traceback(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BACKEND", "remote")
    assert main([]) == 1
    assert "BACKEND=remote needs REMOTE_BASE_URL and REMOTE_MODEL." in capsys.readouterr().err
    monkeypatch.setenv("BACKEND", "local")
    monkeypatch.setenv("PORT", "eighty")
    assert main([]) == 1
    assert "PORT" in capsys.readouterr().err


def test_cli_output_survives_a_windows_redirect(monkeypatch, tmp_path):
    """`extract r.jpg > out.json` on Windows writes in a legacy encoding that lacks many letters."""
    photo = tmp_path / "r.png"
    photo.write_bytes(image_bytes("PNG"))
    reply = json.dumps(json.loads(SAMPLE_OUTPUT) | {"merchant": {"name": "Żabka"}})
    monkeypatch.setattr("receipt_extractor.__main__.create_backend", lambda s: FakeBackend([reply]))
    raw = io.BytesIO()
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(raw, encoding="cp1252", write_through=True))
    assert main(["extract", str(photo)]) == 0
    assert json.loads(raw.getvalue().decode("utf-8"))["merchant"]["name"] == "Żabka"
