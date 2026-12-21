#!/usr/bin/env bash
# Deploy FastAPI ML Service on AWS EC2 (Free Tier t2.micro / t3.micro) with S3 model sync
set -euo pipefail

APP_DIR="/opt/cloud-ml-rest-api"
S3_URI="${MODEL_S3_URI:-}"
IMAGE_NAME="cloud-ml-rest-api:latest"

echo "[1/4] Installing Docker if missing..."
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y docker.io
  sudo systemctl enable --now docker
  sudo usermod -aG docker "$USER"
fi

echo "[2/4] Building container image..."
docker build -t "$IMAGE_NAME" .

echo "[3/4] Stopping existing container (if any)..."
docker rm -f ml-api >/dev/null 2>&1 || true

echo "[4/4] Starting container on port 8000 (DEPLOY_ENV=aws-ec2)..."
docker run -d \
  --name ml-api \
  --restart unless-stopped \
  -p 8000:8000 \
  -e DEPLOY_ENV="aws-ec2" \
  -e MODEL_S3_URI="$S3_URI" \
  "$IMAGE_NAME"

echo "Deployed! Verify with: curl http://localhost:8000/health"
