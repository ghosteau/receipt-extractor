"""Where the model runs: in this process (your GPU or CPU), or on a model server you run."""

from pydantic import SecretStr

from receipt_extractor.backends.base import Backend, BackendUnavailable
from receipt_extractor.config import Settings

__all__ = ["Backend", "BackendUnavailable", "create_backend"]


def _reveal(secret: SecretStr | None) -> str | None:
    """The secret's text. A blank one, as in an unedited .env file, counts as missing."""
    return (secret.get_secret_value() or None) if secret else None


def create_backend(settings: Settings) -> Backend:
    """Build the backend the settings ask for. Loads nothing yet: call its `load` for that."""
    if settings.backend == "remote":
        from receipt_extractor.backends.remote import RemoteBackend

        assert settings.remote_base_url and settings.remote_model, "Settings refuses to be created without these"
        return RemoteBackend(
            settings.remote_base_url,
            settings.remote_model,
            _reveal(settings.remote_api_key),
            max_tokens=settings.max_new_tokens,
            timeout=settings.extract_timeout_s,
        )
    from receipt_extractor.backends.local import LocalBackend

    return LocalBackend(
        settings.model_id,
        settings.device,
        settings.quantization,
        _reveal(settings.hf_token),
        settings.max_new_tokens,
    )
