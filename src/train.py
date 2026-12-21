"""Train a Customer Churn prediction model and persist artifacts locally or to S3."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "contract_months",
    "autopay_enabled",
    "usage_score",
]


def generate_churn_dataset(n_samples: int = 2500, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic, realistic synthetic customer churn dataset."""
    X_raw, y = make_classification(
        n_samples=n_samples,
        n_features=len(FEATURE_NAMES),
        n_informative=5,
        n_redundant=1,
        n_clusters_per_class=2,
        weights=[0.73, 0.27],
        class_sep=1.1,
        random_state=random_state,
    )

    rng = np.random.default_rng(random_state)
    X = np.empty_like(X_raw)
    X[:, 0] = np.clip(np.round((X_raw[:, 0] + 3.0) * 10.0), 1, 72)  # tenure_months
    X[:, 1] = np.clip(np.round(65.0 + X_raw[:, 1] * 20.0, 2), 19.99, 149.99)  # monthly_charges
    X[:, 2] = np.round(X[:, 0] * X[:, 1] * rng.uniform(0.92, 1.05, size=n_samples), 2)  # total_charges
    X[:, 3] = np.clip(np.round(np.abs(X_raw[:, 3]) * 2.0), 0, 12)  # support_tickets
    X[:, 4] = np.where(X_raw[:, 4] > 0.4, 24, np.where(X_raw[:, 4] > -0.3, 12, 1))  # contract_months
    X[:, 5] = (X_raw[:, 5] > 0.0).astype(float)  # autopay_enabled (0 or 1)
    X[:, 6] = np.clip(np.round(50.0 + X_raw[:, 6] * 15.0, 1), 0.0, 100.0)  # usage_score
    return X, y


def train_and_evaluate(output_dir: Path, random_state: int = 42) -> dict[str, Any]:
    """Train the scikit-learn pipeline, evaluate it, and write model artifacts."""
    X, y = generate_churn_dataset(random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=10,
                    min_samples_leaf=3,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    metadata_path = output_dir / "model_metadata.json"

    joblib.dump(pipeline, model_path)

    metadata = {
        "model_name": "customer-churn-rf",
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "features": FEATURE_NAMES,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "metrics": metrics,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def upload_to_s3(local_dir: Path, s3_uri: str, endpoint_url: str | None = None) -> None:
    """Upload trained model and metadata to an S3 prefix (s3://bucket/prefix)."""
    import boto3

    if not s3_uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {s3_uri}")

    without_scheme = s3_uri[5:]
    bucket, _, prefix = without_scheme.partition("/")
    prefix = prefix.rstrip("/")

    s3 = boto3.client("s3", endpoint_url=endpoint_url or None)
    for filename in ("model.joblib", "model_metadata.json"):
        key = f"{prefix}/{filename}" if prefix else filename
        s3.upload_file(str(local_dir / filename), bucket, key)
        print(f"Uploaded {filename} -> s3://{bucket}/{key}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train customer churn ML model.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--s3-uri", type=str, default=None, help="Optional s3://bucket/prefix to upload artifacts")
    parser.add_argument("--s3-endpoint-url", type=str, default=None, help="Optional S3-compatible endpoint (e.g. MinIO)")
    args = parser.parse_args()

    metadata = train_and_evaluate(args.output_dir)
    print(f"Model trained successfully: {json.dumps(metadata, indent=2)}")

    if args.s3_uri:
        upload_to_s3(args.output_dir, args.s3_uri, endpoint_url=args.s3_endpoint_url)


if __name__ == "__main__":
    main()
