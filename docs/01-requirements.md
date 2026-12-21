# 1. Requirements Specification (SDLC Phase 1)

## 1.1 Project Objective
Package a trained Machine Learning classification model (Customer Churn Prediction) as a production-ready REST API using Python and FastAPI, and deploy it across AWS and Google Cloud Platform (GCP) to compare latency, error rates, and operational characteristics under free-tier configurations.

## 1.2 Functional Requirements
- **FR-1 (Single Inference)**: `POST /predict` accepts validated customer usage/billing features and returns binary churn prediction (`0`/`1`), label (`stay`/`churn`), probability, model version, environment tag, and inference latency.
- **FR-2 (Batch Inference)**: `POST /predict/batch` accepts up to 100 records per request and returns vectorized predictions with per-item and total latency.
- **FR-3 (Health Check)**: `GET /health` reports service readiness, model load status, version, environment, and uptime.
- **FR-4 (Telemetry)**: `GET /metrics` exposes request count, error count, error rate percentage, and latency percentiles (`avg`, `p50`, `p95`, `p99`, `max`).
- **FR-5 (Artifact Storage)**: Support loading `model.joblib` from local disk or AWS S3 (`MODEL_S3_URI`), with automatic fallback training if artifacts are absent.

## 1.3 Non-Functional Requirements
- **NFR-1 (Latency)**: P95 inference latency `< 100 ms` on warm instances for single predictions.
- **NFR-2 (Reliability)**: `< 0.5%` 5xx error rate under concurrent load; strict `422` validation for malformed inputs.
- **NFR-3 (Portability)**: Containerized via Docker, configurable via environment variables (`DEPLOY_ENV`, `PORT`, `MODEL_S3_URI`).
- **NFR-4 (Cost)**: Zero-cost / Free-Tier compatible on AWS (EC2 `t2.micro`/`t3.micro` + S3) and GCP (Cloud Run Always Free + Compute Engine `e2-micro`).
