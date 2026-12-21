"""FastAPI REST service for ML model inference with latency and error-rate monitoring."""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response

from app.monitoring import ServiceMonitor
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ChurnPredictionRequest,
    ChurnPredictionResponse,
    HealthResponse,
    MetricsResponse,
)
from app.storage import load_model_bundle

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ml-rest-api")

ENVIRONMENT = os.getenv("DEPLOY_ENV", "local")
monitor = ServiceMonitor(environment=ENVIRONMENT)


class ModelState:
    model: Any = None
    metadata: dict[str, Any] = {}


state = ModelState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load or train the ML model at startup."""
    state.model, state.metadata = load_model_bundle()
    logger.info(
        "Loaded model version=%s environment=%s",
        state.metadata.get("model_version", "unknown"),
        ENVIRONMENT,
    )
    yield


app = FastAPI(
    title="Cloud-Deployed ML Model REST API",
    description=(
        "FastAPI inference service for customer churn prediction with built-in "
        "latency & error-rate telemetry for AWS (EC2, S3) and GCP (Cloud Run, Compute Engine) comparison."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def track_latency_and_errors(request: Request, call_next) -> Response:
    """Measure per-request latency and track HTTP error rates."""
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if request.url.path not in ("/metrics", "/health"):
            monitor.record(elapsed_ms, status_code)
        if "response" in locals():
            response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
            response.headers["X-Environment"] = ENVIRONMENT


def _to_feature_array(item: ChurnPredictionRequest) -> list[float]:
    return [
        float(item.tenure_months),
        float(item.monthly_charges),
        float(item.total_charges),
        float(item.support_tickets),
        float(item.contract_months),
        float(item.autopay_enabled),
        float(item.usage_score),
    ]


@app.get("/", tags=["meta"])
def root() -> dict[str, str]:
    """Basic service metadata endpoint."""
    return {
        "service": "cloud-ml-rest-api",
        "environment": ENVIRONMENT,
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health", response_model=HealthResponse, tags=["operations"])
def health() -> HealthResponse:
    """Readiness and liveness probe endpoint."""
    loaded = state.model is not None
    snapshot = monitor.snapshot()
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        model_loaded=loaded,
        model_version=str(state.metadata.get("model_version", "unknown")),
        environment=ENVIRONMENT,
        uptime_seconds=snapshot["uptime_seconds"],
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["operations"])
def metrics() -> MetricsResponse:
    """Return live latency percentiles and error rate for this deployment."""
    return MetricsResponse(**monitor.snapshot())


@app.post("/predict", response_model=ChurnPredictionResponse, tags=["inference"])
def predict(payload: ChurnPredictionRequest) -> ChurnPredictionResponse:
    """Run single-record ML inference."""
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    start = time.perf_counter()
    features = np.array([_to_feature_array(payload)], dtype=float)
    pred = int(state.model.predict(features)[0])
    prob = float(state.model.predict_proba(features)[0][1])
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    return ChurnPredictionResponse(
        request_id=str(uuid.uuid4()),
        churn_prediction=1 if pred == 1 else 0,
        churn_label="churn" if pred == 1 else "stay",
        churn_probability=round(prob, 4),
        model_version=str(state.metadata.get("model_version", "1.0.0")),
        environment=ENVIRONMENT,
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Run batch ML inference for up to 100 records."""
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    start = time.perf_counter()
    batch_id = str(uuid.uuid4())
    matrix = np.array([_to_feature_array(item) for item in payload.items], dtype=float)
    preds = state.model.predict(matrix)
    probs = state.model.predict_proba(matrix)[:, 1]
    total_ms = round((time.perf_counter() - start) * 1000.0, 3)
    per_item_ms = round(total_ms / len(payload.items), 3)

    results = [
        ChurnPredictionResponse(
            request_id=f"{batch_id}-{idx}",
            churn_prediction=1 if int(pred) == 1 else 0,
            churn_label="churn" if int(pred) == 1 else "stay",
            churn_probability=round(float(prob), 4),
            model_version=str(state.metadata.get("model_version", "1.0.0")),
            environment=ENVIRONMENT,
            latency_ms=per_item_ms,
        )
        for idx, (pred, prob) in enumerate(zip(preds, probs))
    ]

    return BatchPredictionResponse(
        request_id=batch_id,
        count=len(results),
        predictions=results,
        total_latency_ms=total_ms,
    )
