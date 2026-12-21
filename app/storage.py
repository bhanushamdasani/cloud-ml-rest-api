"""Model artifact loader supporting local disk and AWS S3."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib


def _get_s3_client():
    import boto3

    endpoint_url = os.getenv("S3_ENDPOINT_URL", "").strip() or None
    return boto3.client("s3", endpoint_url=endpoint_url)


def _download_from_s3(s3_uri: str, dest_dir: Path) -> None:
    without_scheme = s3_uri[5:]
    bucket, _, prefix = without_scheme.partition("/")
    prefix = prefix.rstrip("/")

    dest_dir.mkdir(parents=True, exist_ok=True)
    s3 = _get_s3_client()
    for filename in ("model.joblib", "model_metadata.json"):
        key = f"{prefix}/{filename}" if prefix else filename
        s3.download_file(bucket, key, str(dest_dir / filename))


def load_model_bundle(artifacts_dir: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """Load model pipeline and metadata from S3 (if MODEL_S3_URI is set) or local artifacts."""
    target_dir = artifacts_dir or Path(os.getenv("MODEL_DIR", "artifacts"))
    s3_uri = os.getenv("MODEL_S3_URI", "").strip()

    model_file = target_dir / "model.joblib"
    metadata_file = target_dir / "model_metadata.json"

    if s3_uri and not model_file.exists():
        _download_from_s3(s3_uri, target_dir)

    if not model_file.exists():
        from src.train import train_and_evaluate

        train_and_evaluate(target_dir)

    model = joblib.load(model_file)
    metadata = (
        json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata_file.exists()
        else {"model_version": "1.0.0"}
    )
    return model, metadata
