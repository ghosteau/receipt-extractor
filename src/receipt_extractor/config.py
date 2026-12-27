"""Settings, read from environment variables or a .env file in the folder you run from."""

from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every setting, with its default. Each is read from the variable of the same name in capitals.

    For example, `model_id` comes from MODEL_ID. Environment variables win over the .env file.
    See .env.example for what each one does.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", protected_namespaces=()
    )

    backend: Literal["local", "remote"] = "local"

    # local backend: the model runs inside this process, on your GPU or CPU
    model_id: str = "google/gemma-4-12B-it"
    device: Literal["auto", "cuda", "cpu", "mps"] = "auto"
    quantization: Literal["4bit", "8bit", "none"] | None = None
    hf_token: SecretStr | None = None
    max_new_tokens: int = Field(4096, ge=1)

    # remote backend: any OpenAI-compatible server you run (Ollama, llama.cpp, vLLM, LM Studio...)
    remote_base_url: str | None = None
    remote_model: str | None = None
    remote_api_key: SecretStr | None = None

    # crop each photo to the receipt and turn sideways ones upright, whichever backend runs the model
    auto_crop: bool = True

    # the API itself
    max_upload_mb: int = Field(15, ge=1)
    extract_timeout_s: float = Field(300.0, gt=0)
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)

    @model_validator(mode="after")
    def remote_needs_a_server(self) -> "Settings":
        if self.backend == "remote" and not (self.remote_base_url and self.remote_model):
            raise ValueError("BACKEND=remote needs REMOTE_BASE_URL and REMOTE_MODEL.")
        return self
