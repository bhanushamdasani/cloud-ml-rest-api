# 3. Testing & Quality Assurance (SDLC Phase 3)

## 3.1 Test Strategy
1. **Unit & Integration Tests (`tests/test_api.py`)**:
   - Verify `/health` returns `200` and `model_loaded: true`.
   - Verify `/predict` returns valid probability `[0, 1]`, expected labels, and `X-Process-Time-Ms` header.
   - Verify `/predict/batch` handles multiple items and enforces batch size limits.
   - Verify invalid inputs (e.g., negative `monthly_charges`, invalid `contract_months`) return `422 Unprocessable Entity` and increment error-rate telemetry.
   - Verify `/metrics` accurately reflects request and error counts.
2. **Continuous Integration (`.github/workflows/ci.yml`)**:
   - Runs `pytest` and validates Docker image build on every push/PR to `main`.
3. **Load & Latency Benchmarking (`scripts/benchmark.py`)**:
   - Sends configurable concurrent requests to each deployed environment and summarizes `p50`, `p95`, `p99`, throughput (RPS), and error rate.
