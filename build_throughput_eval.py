#!/usr/bin/env python3
"""
Locust throughput benchmark for the Build stack (custom HTTP /retrieve endpoint).

Fires each query exactly once (no duplicates, no caching bias), then stops.
Measures QPS, latency percentiles, and error rate.

Usage:
    locust -f build_throughput_eval.py --host <RETRIEVAL_SERVICE_HOST> --users 10 --spawn-rate 10 --headless
"""

import csv
import os
import threading
import time
from datetime import datetime

import pandas as pd
from locust import HttpUser, constant, events, task

_queries: list[str] = []
_index = 0
_index_lock = threading.Lock()
_results_lock = threading.Lock()
_per_request_results: list[dict] = []
_pending = 0  # number of in-flight requests
_pending_lock = threading.Lock()
_start_time: float = 0.0

try:
    df = pd.read_csv("./throughput_dataset.csv").dropna(subset=["query_text"])
    _queries = df["query_text"].tolist()
    print(f"Loaded {len(_queries)} throughput queries.")
except FileNotFoundError:
    print("Error: throughput_dataset.csv not found.")


def _next_query() -> str | None:
    """Atomically grab the next query. Returns None when exhausted."""
    global _index
    with _index_lock:
        if _index >= len(_queries):
            return None
        q = _queries[_index]
        _index += 1
        return q


class RagThroughputUser(HttpUser):
    wait_time = constant(0.001)

    @task
    def send_query(self):
        global _pending
        query_text = _next_query()
        if query_text is None:
            # No more queries — stop this user. When all users stop and
            # no requests are in-flight, quit the runner.
            with _pending_lock:
                if _pending == 0:
                    self.environment.runner.quit()
            self.stop(force=True)
            return

        with _pending_lock:
            _pending += 1

        with self.client.post(
            "/retrieve",
            json={"query": query_text},
            headers={"Content-Type": "application/json"},
            catch_response=True,
            name="POST /retrieve",
            timeout=10.0,
        ) as response:
            latency_ms = response.elapsed.total_seconds() * 1000
            error = ""

            if response.status_code == 200:
                response.success()
            else:
                error = f"HTTP {response.status_code}"
                response.failure(error)

            with _results_lock:
                _per_request_results.append({
                    "query_text": query_text,
                    "latency_ms": round(latency_ms, 2),
                    "status_code": response.status_code,
                    "error": error,
                })

        with _pending_lock:
            _pending -= 1
            if _pending == 0 and _index >= len(_queries):
                self.environment.runner.quit()


@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    global _start_time
    _start_time = time.time()


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    elapsed = time.time() - _start_time if _start_time else 1.0
    total = len(_per_request_results)
    errors = sum(1 for r in _per_request_results if r["error"])
    latencies = sorted(r["latency_ms"] for r in _per_request_results if not r["error"])

    if not latencies:
        print("No successful requests recorded.")
        return

    qps = total / elapsed if elapsed > 0 else 0
    p50 = _percentile(latencies, 50)
    p95 = _percentile(latencies, 95)
    p99 = _percentile(latencies, 99)
    avg = round(sum(latencies) / len(latencies), 2)
    error_rate = (errors / total * 100) if total else 0

    print("\n" + "=" * 50)
    print("THROUGHPUT BENCHMARK RESULTS (BUILD STACK)")
    print("=" * 50)
    print(f"Total Requests : {total}")
    print(f"Elapsed Time   : {elapsed:.1f}s")
    print(f"QPS            : {qps:.2f}")
    print(f"Errors         : {errors} ({error_rate:.1f}%)")
    print(f"Avg Latency    : {avg} ms")
    print(f"p50 Latency    : {p50} ms")
    print(f"p95 Latency    : {p95} ms")
    print(f"p99 Latency    : {p99} ms")
    print("=" * 50 + "\n")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Save per-request details
    detail_file = f"throughput_results_build_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(detail_file, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_text", "latency_ms", "status_code", "error"])
        writer.writeheader()
        writer.writerows(_per_request_results)
    print(f"Per-request details saved to {detail_file}")

    # Append summary to shared history
    summary_file = "throughput_metrics_history.csv"
    file_exists = os.path.isfile(summary_file)
    with open(summary_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Timestamp", "Stack", "Total Requests", "Errors",
                "Error Rate (%)", "QPS", "Avg (ms)", "p50 (ms)", "p95 (ms)", "p99 (ms)",
            ])
        writer.writerow([
            timestamp, "build", total, errors,
            round(error_rate, 2), round(qps, 2), avg, p50, p95, p99,
        ])
    print(f"Summary appended to {summary_file}")


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute a percentile from a sorted list."""
    if not sorted_values:
        return 0.0
    index = int(len(sorted_values) * pct / 100)
    index = min(index, len(sorted_values) - 1)
    return round(sorted_values[index], 2)
