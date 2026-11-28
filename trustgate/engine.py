import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from llama_cpp import Llama

from trustgate.config import MODEL_FILES, ModelVariant, Settings
from trustgate.prompt import (
    LABELS,
    PROMPT_PREFIX,
    PROMPT_SUFFIX,
    STOP_SEQUENCES,
    parse_label,
    sanitize_text,
)
from trustgate.schemas import Label


@dataclass(frozen=True)
class InferenceResult:
    label: Label
    valid_format: bool
    raw_output: str
    truncated: bool
    latency_ms: float
    variant: str
    filename: str


class GGUFEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._llm: Optional[Llama] = None
        self._variant: Optional[str] = None
        self._model_path: Optional[Path] = None
        self._file_size_mib: float = 0.0
        self._prefix_tokens: list[int] = []
        self._suffix_tokens: list[int] = []
        self._text_budget: int = 0

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    @property
    def variant(self) -> Optional[str]:
        return self._variant

    @property
    def model_path(self) -> Optional[Path]:
        return self._model_path

    @property
    def file_size_mib(self) -> float:
        return self._file_size_mib

    def available_variants(self) -> list[ModelVariant]:
        available: list[ModelVariant] = []
        for variant, filename in MODEL_FILES.items():
            if (self.settings.models_dir / filename).is_file():
                available.append(variant)  # type: ignore[arg-type]
        return available

    def load(self, variant: Optional[ModelVariant] = None) -> None:
        path = self.settings.resolve_model_path(variant)
        if not path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {path}")

        resolved_variant = self._resolve_variant_name(variant, path)

        with self._lock:
            if self._llm is not None and self._model_path == path:
                return

            llm = Llama(
                model_path=str(path),
                n_ctx=self.settings.n_ctx,
                n_threads=self.settings.n_threads,
                n_gpu_layers=0,
                verbose=False,
            )

            prefix_tokens = llm.tokenize(PROMPT_PREFIX.encode("utf-8"), add_bos=False, special=True)
            suffix_tokens = llm.tokenize(PROMPT_SUFFIX.encode("utf-8"), add_bos=False, special=True)
            target_reserve = max(
                len(llm.tokenize(lbl.encode("utf-8"), add_bos=False, special=False))
                for lbl in LABELS
            ) + 1
            text_budget = self.settings.max_len - len(prefix_tokens) - len(suffix_tokens) - target_reserve
            if text_budget <= 0:
                if hasattr(llm, "close"):
                    llm.close()
                raise ValueError("max_len is too small for the configured ChatML prompt template.")

            old_llm = self._llm
            self._llm = llm
            self._variant = resolved_variant
            self._model_path = path
            self._file_size_mib = round(path.stat().st_size / (1024 * 1024), 2)
            self._prefix_tokens = prefix_tokens
            self._suffix_tokens = suffix_tokens
            self._text_budget = text_budget

            if old_llm is not None:
                if hasattr(old_llm, "close"):
                    old_llm.close()
                del old_llm
                gc.collect()

    def close(self) -> None:
        with self._lock:
            if self._llm is not None:
                if hasattr(self._llm, "close"):
                    self._llm.close()
                self._llm = None
                self._variant = None
                self._model_path = None
                self._file_size_mib = 0.0
                gc.collect()

    def predict(self, text: str) -> InferenceResult:
        cleaned = sanitize_text(text)

        with self._lock:
            if self._llm is None or self._model_path is None or self._variant is None:
                raise RuntimeError("Model is not loaded.")

            user_tokens = self._llm.tokenize(cleaned.encode("utf-8"), add_bos=False, special=False)
            truncated = len(user_tokens) > self._text_budget
            prompt_tokens = self._prefix_tokens + user_tokens[: self._text_budget] + self._suffix_tokens

            start = time.perf_counter()
            completion = self._llm.create_completion(
                prompt=prompt_tokens,
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                stop=STOP_SEQUENCES,
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

            raw_text = completion["choices"][0]["text"]
            parsed = parse_label(raw_text)

            return InferenceResult(
                label=parsed.label,
                valid_format=parsed.valid_format,
                raw_output=parsed.raw_output,
                truncated=truncated,
                latency_ms=latency_ms,
                variant=self._variant,
                filename=self._model_path.name,
            )

    def _resolve_variant_name(self, variant: Optional[ModelVariant], path: Path) -> str:
        if variant is not None:
            return variant
        for name, filename in MODEL_FILES.items():
            if path.name == filename:
                return name
        return "custom"