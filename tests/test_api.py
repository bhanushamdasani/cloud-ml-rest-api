"""Integration and unit tests for the FastAPI ML inference service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert "environment" in data


def test_predict_single_valid() -> None:
    payload = {
        "tenure_months": 6,
        "monthly_charges": 89.5,
        "total_charges": 537.0,
        "support_tickets": 4,
        "contract_months": 1,
        "autopay_enabled": 0,
        "usage_score": 32.5,
    }
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        assert "X-Process-Time-Ms" in resp.headers
        data = resp.json()
        assert data["churn_prediction"] in (0, 1)
        assert data["churn_label"] in ("stay", "churn")
        assert 0.0 <= data["churn_probability"] <= 1.0
        assert data["latency_ms"] >= 0.0


def test_predict_batch_valid() -> None:
    payload = {
        "items": [
            {
                "tenure_months": 36,
                "monthly_charges": 49.0,
                "total_charges": 1764.0,
                "support_tickets": 0,
                "contract_months": 24,
                "autopay_enabled": 1,
                "usage_score": 82.0,
            },
            {
                "tenure_months": 2,
                "monthly_charges": 110.0,
                "total_charges": 220.0,
                "support_tickets": 6,
                "contract_months": 1,
                "autopay_enabled": 0,
                "usage_score": 18.0,
            },
        ]
    }
    with TestClient(app) as client:
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 2
        assert len(data["predictions"]) == 2


def test_predict_validation_error_and_metrics() -> None:
    invalid_payload = {
        "tenure_months": 6,
        "monthly_charges": -10.0,  # invalid: must be > 0
        "total_charges": 537.0,
        "support_tickets": 4,
        "contract_months": 7,  # invalid: must be 1, 12, or 24
        "autopay_enabled": 0,
        "usage_score": 32.5,
    }
    with TestClient(app) as client:
        bad_resp = client.post("/predict", json=invalid_payload)
        assert bad_resp.status_code == 422

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics = metrics_resp.json()
        assert metrics["total_requests"] >= 1
        assert metrics["error_count"] >= 1
        assert metrics["error_rate_percent"] > 0.0
