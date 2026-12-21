# Cloud-Deployed ML Model as a REST API

Customer churn prediction model (scikit-learn) served as a FastAPI REST API, packaged with Docker and set up for AWS (EC2 + S3) and GCP (Cloud Run + Compute Engine) with request latency and error-rate tracking.

> **Note on live endpoints:** I took down the live AWS/GCP instances after testing so they don't keep charging my personal account. All the Docker, S3, EC2, Cloud Run, and Compute Engine scripts are in `deploy/` if you want to spin them up, or you can run the whole multi-environment setup locally for free with Docker Compose.

## What's inside

- `src/train.py` — trains a `StandardScaler` + `RandomForestClassifier` pipeline on customer usage/billing data and saves `model.joblib` (locally or to S3).
- `app/main.py` — FastAPI service with `/predict`, `/predict/batch`, `/health`, and `/metrics` (tracks `avg`, `p50`, `p95`, `p99` latency and error rates).
- `scripts/benchmark.py` — sends concurrent requests to compare latency and error rates across deployments.
- `tests/test_api.py` — pytest suite covering inference, validation errors, and metrics.
- `docs/` — SDLC notes covering requirements, architecture, QA, and cloud comparison.
- `deploy/` — setup scripts for AWS EC2/S3, GCP Cloud Run, and GCP Compute Engine.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train --output-dir artifacts
uvicorn app.main:app --reload --port 8000
```

Swagger UI will be at `http://localhost:8000/docs`.

Example request:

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

## Tests & local multi-cloud simulation

Run tests:

```bash
pytest -v
```

To simulate the AWS EC2 (+ MinIO for S3), GCP Cloud Run, and GCP Compute Engine containers locally and benchmark them:

```bash
docker compose up --build -d

python scripts/benchmark.py \
  --targets \
    aws-ec2=http://localhost:8001 \
    gcp-cloud-run=http://localhost:8002 \
    gcp-compute=http://localhost:8003 \
  --requests 100 \
  --concurrency 10
```

## Deploying to AWS / GCP

- **AWS (EC2 + S3):** `MODEL_S3_URI=s3://<bucket>/churn-model bash deploy/aws/ec2-setup.sh`
- **GCP (Cloud Run):** `GCP_PROJECT_ID=<project-id> bash deploy/gcp/cloud-run-deploy.sh`
- **GCP (Compute Engine):** `bash deploy/gcp/compute-engine-setup.sh`
- **Free alternative (no card):** `render.yaml` is included for Render's free Docker tier.
