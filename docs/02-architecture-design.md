# 2. Architecture & System Design (SDLC Phase 2)

## 2.1 High-Level Architecture

```text
Client / Benchmark Script
         │
         ├──► AWS EC2 (t2.micro / Docker) ◄── S3 Bucket (model.joblib)
         ├──► GCP Cloud Run (Serverless Container)
         └──► GCP Compute Engine (e2-micro / Docker)
                   │
                   ▼
         FastAPI Inference Service
           ├── Middleware: Latency & Error-Rate Monitor
           ├── Pydantic v2 Schema Validation
           └── Scikit-Learn Pipeline (StandardScaler + RandomForest)
```

## 2.2 Component Design
1. **Training Pipeline (`src/train.py`)**:
   - Generates deterministic customer churn dataset (`2,500` records, 7 features).
   - Trains a `StandardScaler` + `RandomForestClassifier` pipeline.
   - Outputs `artifacts/model.joblib` and `artifacts/model_metadata.json`, with optional S3 upload.
2. **Inference Service (`app/main.py`)**:
   - Loads model once during FastAPI `lifespan` startup.
   - HTTP middleware records wall-clock latency (`time.perf_counter()`) and status codes into `ServiceMonitor`, attaching `X-Process-Time-Ms` and `X-Environment` headers.
3. **Storage Adapter (`app/storage.py`)**:
   - Abstracts local filesystem vs AWS S3 model retrieval.

## 2.3 API Contract Summary
| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Service metadata |
| `/health` | `GET` | Liveness & model readiness |
| `/metrics` | `GET` | Latency percentiles & error rate |
| `/predict` | `POST` | Single-record churn prediction |
| `/predict/batch` | `POST` | Batch predictions (1–100 items) |
