# Cloud-Deployed ML Model as a REST API

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikit-learn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A production-structured **Customer Churn Prediction** Machine Learning service packaged as a **FastAPI** REST API, built following a complete **SDLC** (Requirements → Architecture → Implementation → Testing → Multi-Cloud Deployment), with built-in **latency percentiles (`p50`/`p95`/`p99`)** and **error-rate monitoring**.

> **Deployment Status & Cost Note**: Cloud deployment pipelines for **AWS (EC2, S3)** and **GCP (Cloud Run, Compute Engine)** are fully implemented, containerized, and ready to go live on demand. Live cloud endpoints are currently **spun down to avoid ongoing personal AWS/GCP billing** while showcasing this as a learning/portfolio project. You can run and benchmark the full multi-cloud architecture **100% free** locally via Docker Compose + MinIO S3, or deploy it in one click on Render Free Tier.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / Benchmark Script"] --> AWS["AWS EC2 (or Docker Sim :8001)"]
    Client --> CR["GCP Cloud Run (or Docker Sim :8002)"]
    Client --> GCE["GCP Compute Engine (or Docker Sim :8003)"]

    S3["AWS S3 / Local MinIO"] -. "model.joblib" .-> AWS

    subgraph Service["FastAPI Inference Service"]
        MW["Latency & Error-Rate Middleware"] --> Val["Pydantic v2 Validation"]
        Val --> Model["Scikit-Learn Pipeline (Scaler + RandomForest)"]
    end
```

---

## Key Engineering Highlights
- **ML Pipeline (`src/train.py`)**: Trains a `StandardScaler` + `RandomForestClassifier` pipeline on 7 customer billing/engagement features, logs `accuracy`, `f1_score`, and `roc_auc`, and persists `model.joblib` locally or to S3/MinIO.
- **Observable REST API (`app/main.py`)**:
  - `POST /predict` — Single-record inference with Pydantic v2 validation
  - `POST /predict/batch` — Vectorized batch inference (up to 100 records)
  - `GET /health` — Liveness & model readiness probe
  - `GET /metrics` — Live `avg`, `p50`, `p95`, `p99` latency and HTTP error-rate telemetry
  - Response headers: `X-Process-Time-Ms` and `X-Environment`
- **Structured SDLC Documentation (`docs/`)**:
  - [01 — Requirements Specification](docs/01-requirements.md)
  - [02 — Architecture & System Design](docs/02-architecture-design.md)
  - [03 — Testing & QA Strategy](docs/03-testing-and-qa.md)
  - [04 — Multi-Cloud Deployment & Comparison](docs/04-deployment-comparison.md)
- **Automated CI/CD (`.github/workflows/`)**:
  - `ci.yml`: Runs `pytest` and validates the `Dockerfile` build on every push.
  - `deploy-cloud.yml`: Manual `workflow_dispatch` CD pipeline ready for AWS S3 & GCP Cloud Run once cloud credits/secrets are added.

---

## Quickstart (100% Free Local Setup)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Train the ML model
python -m src.train --output-dir artifacts

# 3. Start the FastAPI service
uvicorn app.main:app --reload --port 8000

# 4. Run automated tests
pytest -v
```

Open interactive Swagger UI at `http://localhost:8000/docs`, or test via `curl`:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 6,
    "monthly_charges": 89.5,
    "total_charges": 537.0,
    "support_tickets": 4,
    "contract_months": 1,
    "autopay_enabled": 0,
    "usage_score": 32.5
  }'
```

---

## Free Multi-Cloud Simulation & Benchmarking (No Billing Needed)

Spin up **3 resource-constrained environments** plus **MinIO (S3-compatible object storage)** locally with Docker Compose:

```bash
docker compose up --build -d
```

Then run the benchmark script across all 3 simulated environments:

```bash
python scripts/benchmark.py \
  --targets \
    aws-ec2-sim=http://localhost:8001 \
    gcp-cloudrun-sim=http://localhost:8002 \
    gcp-gce-sim=http://localhost:8003 \
  --requests 100 \
  --concurrency 10
```

This outputs a Markdown comparison table of **Error Rate (%)**, **RPS**, **Avg**, **P50**, **P95**, and **P99** latency.

---

## Free Live Hosting (No Credit Card Required)

To showcase a live public API URL on your resume immediately:
1. Push this repo to GitHub.
2. In [Render](https://dashboard.render.com/blueprints), create a new Blueprint from your repo — it uses [`render.yaml`](render.yaml) (`plan: free`, Docker runtime) to deploy your FastAPI `/docs` and `/predict` endpoints for free.

---

## Credit-Ready AWS & GCP Deployment

When you activate AWS or GCP credits, deploy directly using the included scripts or `.github/workflows/deploy-cloud.yml`:

| Target | Command / Script | Notes |
| :--- | :--- | :--- |
| **AWS (EC2 + S3)** | `MODEL_S3_URI=s3://<bucket>/churn-model bash deploy/aws/ec2-setup.sh` | Syncs model from S3, runs Docker container |
| **GCP (Cloud Run)** | `GCP_PROJECT_ID=<id> bash deploy/gcp/cloud-run-deploy.sh` | Serverless container (`512Mi`, `1 vCPU`) |
| **GCP (Compute Engine)** | `bash deploy/gcp/compute-engine-setup.sh` | VM deployment (`e2-micro` compatible) |
