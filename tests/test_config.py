from pathlib import Path

import pytest
from pydantic import ValidationError

from receipt_extractor.config import Settings

ENV_NAMES = (
    "BACKEND",
    "MODEL_ID",
    "DEVICE",
    "QUANTIZATION",
    "HF_TOKEN",
    "MAX_NEW_TOKENS",
    "AUTO_CROP",
    "REMOTE_BASE_URL",
    "REMOTE_MODEL",
    "REMOTE_API_KEY",
    "MAX_UPLOAD_MB",
    "EXTRACT_TIMEOUT_S",
    "HOST",
    "PORT",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_defaults():
    s = Settings(_env_file=None)
    assert s.backend == "local"
    assert s.model_id == "google/gemma-4-12B-it"
    assert s.device == "auto" and s.quantization is None and s.hf_token is None
    assert s.max_new_tokens == 4096
    assert s.remote_base_url is None and s.remote_model is None and s.remote_api_key is None
    assert s.max_upload_mb == 15 and s.extract_timeout_s == 300.0
    assert s.host == "127.0.0.1" and s.port == 8000


def test_the_example_file_shows_the_real_defaults():
    """People copy .env.example as it is, so a line left behind would quietly override a new default."""
    copied = Settings(_env_file=Path(__file__).parent.parent / ".env.example")
    assert copied.model_dump(exclude={"hf_token"}) == Settings(_env_file=None).model_dump(exclude={"hf_token"})
    assert copied.hf_token.get_secret_value() == ""


def test_reads_spec_env_var_names(monkeypatch):
    env = {
        "BACKEND": "remote",
        "REMOTE_BASE_URL": "http://s/v1",
        "REMOTE_MODEL": "m",
        "REMOTE_API_KEY": "k",
        "MODEL_ID": "x/y",
        "DEVICE": "cpu",
        "QUANTIZATION": "none",
        "HF_TOKEN": "t",
        "MAX_NEW_TOKENS": "512",
        "MAX_UPLOAD_MB": "5",
        "EXTRACT_TIMEOUT_S": "30",
        "HOST": "0.0.0.0",
        "PORT": "9000",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    s = Settings(_env_file=None)
    assert (s.backend, s.remote_base_url, s.remote_model, s.remote_api_key.get_secret_value()) == (
        "remote",
        "http://s/v1",
        "m",
        "k",
    )
    assert (s.model_id, s.device, s.quantization, s.hf_token.get_secret_value()) == ("x/y", "cpu", "none", "t")
    assert (s.max_new_tokens, s.max_upload_mb, s.extract_timeout_s, s.host, s.port) == (512, 5, 30.0, "0.0.0.0", 9000)


def test_remote_requires_url_and_model(monkeypatch):
    monkeypatch.setenv("BACKEND", "remote")
    with pytest.raises(ValidationError, match="REMOTE_BASE_URL"):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("name", "value"),
    [("PORT", "0"), ("PORT", "70000"), ("MAX_UPLOAD_MB", "0"), ("EXTRACT_TIMEOUT_S", "-1"), ("MAX_NEW_TOKENS", "0")],
)
def test_impossible_values_are_refused(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError, match=name.lower()):
        Settings(_env_file=None)


def test_cropping_is_on_unless_turned_off(monkeypatch):
    assert Settings(_env_file=None).auto_crop is True
    monkeypatch.setenv("AUTO_CROP", "false")
    assert Settings(_env_file=None).auto_crop is False
