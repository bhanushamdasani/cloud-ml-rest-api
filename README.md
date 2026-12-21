# Cloud-Deployed ML Model as a REST API

Production-ready **Customer Churn Prediction** Machine Learning service packaged with **Python** and **FastAPI**, built following a structured SDLC and designed for free-tier multi-cloud deployment on **AWS (EC2, S3)** and **Google Cloud Platform (Cloud Run, Compute Engine)** with built-in latency and error-rate monitoring.

## Key Features
- **ML Pipeline (`src/train.py`)**: `StandardScaler` + `RandomForestClassifier` trained on customer usage and billing features, persisted with `joblib` and optional **AWS S3** upload/download.
- **FastAPI REST Service (`app/main.py`)**:
  - `POST /predict` — Single-record inference with Pydantic v2 validation
  - `POST /predict/batch` — Batch inference (up to 100 records)
  - `GET /health` — Readiness probe and model version status
  - `GET /metrics` — Live `avg`, `p50`, `p95`, `p99` latency and HTTP error-rate telemetry
- **Structured SDLC Documentation (`docs/`)**:
  - [Requirements Specification](docs/01-requirements.md)
  - [Architecture & System Design](docs/02-architecture-design.md)
  - [Testing & QA Strategy](docs/03-testing-and-qa.md)
  - [Multi-Cloud Deployment & Comparison](docs/04-deployment-comparison.md)
- **Automated CI (`.github/workflows/ci.yml`)**: Runs `pytest` and validates the Docker build on every push.

## Project Structure

```text
cloud-ml-rest-api/
├── app/
│   ├── main.py          # FastAPI app + latency/error middleware
│   ├── monitoring.py    # Thread-safe percentile & error-rate tracker
│   ├── schemas.py       # Pydantic v2 request/response schemas
│   └── storage.py       # Local & AWS S3 model loader
├── src/
│   └── train.py         # Model training, evaluation & S3 upload
├── tests/
│   └── test_api.py      # Pytest integration & validation tests
├── scripts/
│   └── benchmark.py     # Multi-environment latency & error-rate benchmarker
├── deploy/
│   ├── aws/ec2-setup.sh
│   └── gcp/
│       ├── cloud-run-deploy.sh
│       └── compute-engine-setup.sh
├── docs/                # SDLC documentation (Requirements -> Deployment)
├── Dockerfile
└── requirements.txt
```

## Quickstart (Local)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Train the ML model
python -m src.train --output-dir artifacts

# 3. Run the REST API
uvicorn app.main:app --reload --port 8000

# 4. Run tests
pytest -v
```

Interactive Swagger docs are available at `http://localhost:8000/docs`.

## Multi-Cloud Free-Tier Deployment

### AWS (EC2 + S3)
1. Upload model artifacts to S3 (optional):
   ```bash
   python -m src.train --output-dir artifacts --s3-uri s3://<your-bucket>/churn-model
   ```
2. On an AWS Free Tier `t2.micro` / `t3.micro` instance:
   ```bash
   MODEL_S3_URI=s3://<your-bucket>/churn-model bash deploy/aws/ec2-setup.sh
   ```

### GCP (Cloud Run — Always Free Tier)
```bash
GCP_PROJECT_ID=<your-project-id> bash deploy/gcp/cloud-run-deploy.sh
```

### GCP (Compute Engine — `e2-micro` Always Free Tier)
```bash
bash deploy/gcp/compute-engine-setup.sh
```

## Comparing Environments (Latency & Error Rates)

```bash
python scripts/benchmark.py \
  --targets \
    aws-ec2=http://<EC2_IP>:8000 \
    gcp-cloud-run=https://<CLOUD_RUN_URL> \
    gcp-compute=http://<GCE_IP>:8000 \
  --requests 100 \
  --concurrency 10
```
