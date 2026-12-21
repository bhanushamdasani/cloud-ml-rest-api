#!/usr/bin/env bash
# Deploy FastAPI ML Service on GCP Compute Engine (e2-micro Always Free tier)
set -euo pipefail

IMAGE_NAME="cloud-ml-rest-api:latest"

if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y docker.io
  sudo systemctl enable --now docker
fi

docker build -t "$IMAGE_NAME" .
docker rm -f ml-api >/dev/null 2>&1 || true

docker run -d \
  --name ml-api \
  --restart unless-stopped \
  -p 8000:8000 \
  -e DEPLOY_ENV="gcp-compute-engine" \
  "$IMAGE_NAME"

echo "Deployed! Verify with: curl http://localhost:8000/health"
