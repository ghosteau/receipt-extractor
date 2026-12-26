"""Where the model runs: in this process (your GPU or CPU), or on a model server you run."""

from receipt_extractor.backends.base import Backend, BackendUnavailable
from receipt_extractor.config import Settings

__all__ = ["Backend", "BackendUnavailable", "create_backend"]


def _secret(value) -> str | None:
    return (value.get_secret_value() or None) if value is not None else None


def create_backend(settings: Settings) -> Backend:
    """Build the backend the settings ask for. Loads nothing yet: call its `load` for that."""
    if settings.backend == "remote":
        from receipt_extractor.backends.remote import RemoteBackend

        return RemoteBackend(
            settings.remote_base_url,
            settings.remote_model,
            _secret(settings.remote_api_key),
            max_tokens=settings.max_new_tokens,
            timeout=settings.extract_timeout_s,
        )
    from receipt_extractor.backends.local import LocalBackend

    return LocalBackend(
        settings.model_id,
        settings.device,
        settings.quantization,
        _secret(settings.hf_token),
        settings.max_new_tokens,
    )
