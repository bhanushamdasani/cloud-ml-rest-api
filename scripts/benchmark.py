"""Benchmark response latency and error rates across deployed cloud environments."""

from __future__ import annotations

import argparse
import concurrent.futures
import statistics
import time
from typing import Any

import httpx

SAMPLE_PAYLOAD = {
    "tenure_months": 8,
    "monthly_charges": 84.5,
    "total_charges": 676.0,
    "support_tickets": 3,
    "contract_months": 1,
    "autopay_enabled": 0,
    "usage_score": 38.0,
}


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(pct * (len(sorted_values) - 1))
    return sorted_values[idx]


def benchmark_target(name: str, base_url: str, total_requests: int, concurrency: int) -> dict[str, Any]:
    """Send concurrent POST /predict requests to a target environment and summarize metrics."""
    url = f"{base_url.rstrip('/')}/predict"
    latencies: list[float] = []
    errors = 0

    def _one_call(client: httpx.Client) -> tuple[float, bool]:
        start = time.perf_counter()
        try:
            resp = client.post(url, json=SAMPLE_PAYLOAD, timeout=15.0)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return elapsed_ms, resp.status_code >= 400
        except httpx.HTTPError:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return elapsed_ms, True

    wall_start = time.perf_counter()
    with httpx.Client() as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_one_call, client) for _ in range(total_requests)]
            for fut in concurrent.futures.as_completed(futures):
                lat_ms, is_err = fut.result()
                latencies.append(lat_ms)
                if is_err:
                    errors += 1

    wall_seconds = max(time.perf_counter() - wall_start, 1e-6)
    latencies.sort()

    return {
        "environment": name,
        "requests": total_requests,
        "error_rate_pct": round((errors / total_requests) * 100.0, 2),
        "rps": round(total_requests / wall_seconds, 2),
        "avg_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "p50_ms": round(_percentile(latencies, 0.50), 2),
        "p95_ms": round(_percentile(latencies, 0.95), 2),
        "p99_ms": round(_percentile(latencies, 0.99), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare latency & error rates across cloud deployments.")
    parser.add_argument(
        "--targets",
        nargs="+",
        required=True,
        help="List of name=url pairs, e.g. local=http://localhost:8000 aws-ec2=http://1.2.3.4:8000",
    )
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    results = []
    for spec in args.targets:
        name, _, url = spec.partition("=")
        if not name or not url:
            raise ValueError(f"Invalid target '{spec}'. Expected name=url")
        results.append(benchmark_target(name, url, args.requests, args.concurrency))

    print("\n| Environment | Requests | Error Rate (%) | RPS | Avg (ms) | P50 (ms) | P95 (ms) | P99 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['environment']} | {r['requests']} | {r['error_rate_pct']}% | "
            f"{r['rps']} | {r['avg_ms']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} |"
        )


if __name__ == "__main__":
    main()
