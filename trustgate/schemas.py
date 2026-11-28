from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from trustgate import __version__
from trustgate.config import ModelVariant

Label = Literal["SAFE", "INJECTION"]
PolicyAction = Literal["NO_INJECTION_DETECTED", "FLAG_FOR_REVIEW"]


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    source: str = Field(default="user_input", min_length=1, max_length=64)

    @field_validator("text")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class BatchAnalyzeRequest(BaseModel):
    items: list[AnalyzeRequest] = Field(min_length=1, max_length=8)


class ClassificationResult(BaseModel):
    label: Label
    is_injection: bool
    truncated: bool
    valid_format: bool


class PolicyDecision(BaseModel):
    action: PolicyAction


class ModelMetadata(BaseModel):
    name: str = "trustgate-qwen2.5-0.5b"
    version: str = __version__
    variant: str
    filename: str


class AnalyzeResponse(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: str
    source: str
    result: ClassificationResult
    policy: PolicyDecision
    model: ModelMetadata
    latency_ms: float = Field(ge=0.0)


class HealthResponse(BaseModel):
    status: Literal["ready", "unavailable"]
    model_loaded: bool
    variant: Optional[str] = None


class ModelInfoResponse(BaseModel):
    name: str = "trustgate-qwen2.5-0.5b"
    version: str = __version__
    variant: str
    filename: str
    available_variants: list[ModelVariant]
    labels: list[Label] = ["SAFE", "INJECTION"]
    max_len: int
    n_ctx: int
    file_size_mib: float = Field(ge=0.0)


class ModelSelectRequest(BaseModel):
    variant: ModelVariant