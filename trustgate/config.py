import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelVariant = Literal["q4_k_m", "q8_0"]

MODEL_FILES: dict[str, str] = {
    "q4_k_m": "trustgate-qwen2.5-0.5b-q4_k_m.gguf",
    "q8_0": "trustgate-qwen2.5-0.5b-q8_0.gguf",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_variant: ModelVariant = "q4_k_m"
    models_dir: Path = Path("models")
    model_path: Optional[Path] = None
    n_ctx: int = Field(default=1024, ge=256)
    max_len: int = Field(default=512, ge=64)
    n_threads: int = Field(default_factory=lambda: min(6, os.cpu_count() or 2), ge=1)

    @field_validator("model_path", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def resolve_model_path(self, variant: Optional[ModelVariant] = None) -> Path:
        if variant is None and self.model_path is not None:
            return self.model_path
        selected = variant or self.model_variant
        return self.models_dir / MODEL_FILES[selected]


@lru_cache
def get_settings() -> Settings:
    return Settings()