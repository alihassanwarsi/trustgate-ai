import uuid

from trustgate.config import ModelVariant
from trustgate.engine import GGUFEngine
from trustgate.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    BatchAnalyzeRequest,
    ClassificationResult,
    HealthResponse,
    ModelInfoResponse,
    ModelMetadata,
    PolicyAction,
    PolicyDecision,
)


class TriageService:
    def __init__(self, engine: GGUFEngine) -> None:
        self.engine = engine

    def startup(self) -> None:
        self.engine.load()

    def shutdown(self) -> None:
        self.engine.close()

    def health(self) -> HealthResponse:
        loaded = self.engine.is_loaded
        return HealthResponse(
            status="ready" if loaded else "unavailable",
            model_loaded=loaded,
            variant=self.engine.variant,
        )

    def model_info(self) -> ModelInfoResponse:
        if not self.engine.is_loaded or self.engine.model_path is None or self.engine.variant is None:
            raise RuntimeError("Model is not loaded.")

        return ModelInfoResponse(
            variant=self.engine.variant,
            filename=self.engine.model_path.name,
            available_variants=self.engine.available_variants(),
            max_len=self.engine.settings.max_len,
            n_ctx=self.engine.settings.n_ctx,
            file_size_mib=self.engine.file_size_mib,
        )

    def select_model(self, variant: ModelVariant) -> ModelInfoResponse:
        self.engine.load(variant)
        return self.model_info()

    def analyze(self, request: AnalyzeRequest) -> AnalyzeResponse:
        prediction = self.engine.predict(request.text)
        is_injection = prediction.label == "INJECTION"
        should_flag = is_injection or prediction.truncated or not prediction.valid_format
        action: PolicyAction = "FLAG_FOR_REVIEW" if should_flag else "NO_INJECTION_DETECTED"

        return AnalyzeResponse(
            request_id=uuid.uuid4().hex,
            source=request.source,
            result=ClassificationResult(
                label=prediction.label,
                is_injection=is_injection,
                truncated=prediction.truncated,
                valid_format=prediction.valid_format,
            ),
            policy=PolicyDecision(action=action),
            model=ModelMetadata(
                variant=prediction.variant,
                filename=prediction.filename,
            ),
            latency_ms=prediction.latency_ms,
        )

    def analyze_batch(self, request: BatchAnalyzeRequest) -> list[AnalyzeResponse]:
        return [self.analyze(item) for item in request.items]