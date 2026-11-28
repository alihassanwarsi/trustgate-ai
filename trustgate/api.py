from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request

from trustgate import __version__
from trustgate.config import get_settings
from trustgate.engine import GGUFEngine
from trustgate.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    BatchAnalyzeRequest,
    HealthResponse,
    ModelInfoResponse,
    ModelSelectRequest,
)
from trustgate.service import TriageService


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    service = TriageService(GGUFEngine(settings))
    service.startup()
    app.state.service = service
    try:
        yield
    finally:
        service.shutdown()


app = FastAPI(
    title="TrustGate AI",
    version=__version__,
    lifespan=lifespan,
)


def get_service(request: Request) -> TriageService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Triage service is not initialized.")
    return service


@app.get("/health", response_model=HealthResponse)
def health(service: TriageService = Depends(get_service)) -> HealthResponse:
    return service.health()


@app.get("/api/v1/model", response_model=ModelInfoResponse)
def model_info(service: TriageService = Depends(get_service)) -> ModelInfoResponse:
    try:
        return service.model_info()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/model/select", response_model=ModelInfoResponse)
def select_model(
    payload: ModelSelectRequest,
    service: TriageService = Depends(get_service),
) -> ModelInfoResponse:
    try:
        return service.select_model(payload.variant)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/analyze", response_model=AnalyzeResponse)
def analyze(
    payload: AnalyzeRequest,
    service: TriageService = Depends(get_service),
) -> AnalyzeResponse:
    try:
        return service.analyze(payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/analyze/batch", response_model=list[AnalyzeResponse])
def analyze_batch(
    payload: BatchAnalyzeRequest,
    service: TriageService = Depends(get_service),
) -> list[AnalyzeResponse]:
    try:
        return service.analyze_batch(payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc