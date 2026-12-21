# 4. Multi-Cloud Deployment & Environment Comparison (SDLC Phase 4)

## 4.1 Free-Tier Deployment Matrix

| Platform | Service | Tier / Machine | Model Source | Cold Start Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **AWS** | EC2 + S3 | `t2.micro` / `t3.micro` (Free Tier) | S3 (`MODEL_S3_URI`) | Always warm (VM) |
| **GCP** | Cloud Run | 2M requests/mo (Always Free) | Baked in container | Scale-to-zero cold start |
| **GCP** | Compute Engine | `e2-micro` (`us-west1`/`us-central1`/`us-east1` Always Free) | Baked in container | Always warm (VM) |

## 4.2 Latency & Error-Rate Comparison Methodology
Run `scripts/benchmark.py` against all deployed endpoints from the same client network:

```bash
python scripts/benchmark.py \
  --targets \
    aws-ec2=http://<EC2_PUBLIC_IP>:8000 \
    gcp-cloud-run=https://<CLOUD_RUN_URL> \
    gcp-compute=http://<GCE_PUBLIC_IP>:8000 \
  --requests 100 \
  --concurrency 10
```

## 4.3 Expected Trade-offs
- **AWS EC2 (`t2.micro`) & GCP Compute Engine (`e2-micro`)**: Consistent low tail latency (`p95`/`p99`) because the Uvicorn worker stays resident in memory, at the cost of manual OS/Docker maintenance.
- **GCP Cloud Run**: Zero server management and automatic HTTPS/autoscaling, with higher `p99` latency on the first request after idle scale-down (cold start).
