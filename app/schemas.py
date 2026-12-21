"""Pydantic request and response schemas for the ML inference API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChurnPredictionRequest(BaseModel):
    """Input feature payload for a single customer churn prediction."""

    tenure_months: float = Field(..., ge=0, le=120, description="Months the customer has been subscribed")
    monthly_charges: float = Field(..., gt=0, le=1000, description="Current monthly bill in USD")
    total_charges: float = Field(..., ge=0, le=100000, description="Cumulative charges to date in USD")
    support_tickets: int = Field(..., ge=0, le=100, description="Number of support tickets opened")
    contract_months: Literal[1, 12, 24] = Field(..., description="Contract term length in months")
    autopay_enabled: Literal[0, 1] = Field(..., description="Whether autopay is enabled (1) or not (0)")
    usage_score: float = Field(..., ge=0, le=100, description="Product engagement score (0-100)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "tenure_months": 6,
                "monthly_charges": 89.5,
                "total_charges": 537.0,
                "support_tickets": 4,
                "contract_months": 1,
                "autopay_enabled": 0,
                "usage_score": 32.5,
            }
        }
    }


class ChurnPredictionResponse(BaseModel):
    """Prediction output for a single customer."""

    request_id: str
    churn_prediction: Literal[0, 1]
    churn_label: Literal["stay", "churn"]
    churn_probability: float
    model_version: str
    environment: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    """Batch prediction input payload."""

    items: list[ChurnPredictionRequest] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    """Batch prediction output payload."""

    request_id: str
    count: int
    predictions: list[ChurnPredictionResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    """Service health and model readiness response."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_version: str
    environment: str
    uptime_seconds: float


class MetricsResponse(BaseModel):
    """Runtime latency and error-rate telemetry."""

    environment: str
    uptime_seconds: float
    total_requests: int
    error_count: int
    error_rate_percent: float
    latency_ms: dict[str, float]
