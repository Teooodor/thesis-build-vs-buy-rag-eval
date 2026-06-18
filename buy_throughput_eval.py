#!/usr/bin/env python3
"""
Bedrock Knowledge Base throughput benchmark — Buy Stack.

Fires each query exactly once with configurable concurrency (ThreadPoolExecutor).
Measures QPS, latency percentiles, and error rate.

Usage:
    python buy_throughput_eval.py --knowledge-base-id <KNOWLEDGE_BASE_ID>
    python buy_throughput_eval.py --knowledge-base-id <KNOWLEDGE_BASE_ID> --concurrency 5
"""

import argparse
import csv
import os
import queue
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Throughput benchmark for Bedrock Knowledge Base (Buy stack)."
    )
    parser.add_argument("--knowledge-base-id", required=True, help="Bedrock Knowledge Base ID")
    parser.add_argument("--region", default="us-east-1", help="AWS region (default: us-east-1)")
    parser.add_argument("--concurrency", type=int, default=10, help="Number of concurrent threads (default: 10)")
    parser.add_argument("--limit", type=int, default=5, help="Number of results per retrieve call (default: 5)")
    parser.add_argument(
        "--dataset",
        default="./throughput_dataset.csv",
        help="Path to throughput dataset CSV",
    )
    return parser.parse_args()


def retrieve_throughput(
    client: Any, knowledge_base_id: str, query_text: str, limit: int
) -> tuple[float, bool, str]:
    """
    Call Bedrock KB retrieve API and return (latency_ms, success, error).

    Simplified version of bedrock_kb_benchmark.retrieve() — no result parsing.
    """
    start = time.perf_counter()
    try:
        client.retrieve(
            knowledgeBaseId=knowledge_base_id,
            retrievalQuery={"text": query_text},
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": limit,
                    "overrideSearchType": "HYBRID",
                }
            },
        )
        latency_ms = (time.perf_counter() - start) * 1000
        return latency_ms, True, ""
    except (ClientError, BotoCoreError) as e:
        latency_ms = (time.perf_counter() - start) * 1000
        error_type = "ThrottlingException" if "Throttling" in str(e) else str(e)
        return latency_ms, False, error_type


def compute_percentile(sorted_values: list[float], pct: float) -> float:
    """Compute a percentile from a sorted list."""
    if not sorted_values:
        return 0.0
    index = int(len(sorted_values) * pct / 100)
    index = min(index, len(sorted_values) - 1)
    return round(sorted_values[index], 2)


def worker(
    client: Any,
    knowledge_base_id: str,
    limit: int,
    query_queue: queue.Queue,
    results: list,
) -> None:
    """Worker thread: pull queries from queue until empty."""
    while True:
        try:
            query_text = query_queue.get_nowait()
        except queue.Empty:
            return

        latency_ms, success, error = retrieve_throughput(
            client, knowledge_base_id, query_text, limit
        )
        results.append({
            "query_text": query_text,
            "latency_ms": round(latency_ms, 2),
            "success": success,
            "error": error,
        })
        query_queue.task_done()


def main() -> None:
    args = parse_args()

    # Load dataset
    if not os.path.isfile(args.dataset):
        print(f"Error: dataset file not found: {args.dataset}")
        raise SystemExit(1)

    df = pd.read_csv(args.dataset).dropna(subset=["query_text"])
    queries = df["query_text"].tolist()
    total = len(queries)

    print(f"Loaded {total} queries from {args.dataset}")
    print(f"Knowledge Base ID: {args.knowledge_base_id}")
    print(f"Region: {args.region}, Concurrency: {args.concurrency}, Limit: {args.limit}\n")

    # Build queue — each query fired exactly once
    query_queue: queue.Queue = queue.Queue()
    for q in queries:
        query_queue.put(q)

        results: list[dict] = []

    # Create Bedrock client
    client = boto3.client(service_name="bedrock-agent-runtime", region_name=args.region)

    # Run workers
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(worker, client, args.knowledge_base_id, args.limit, query_queue, results)
            for _ in range(args.concurrency)
        ]
        # Wait for all workers to finish
        for f in as_completed(futures):
            f.result()  # re-raises exceptions if any

    elapsed = time.time() - start_time

    # Compute aggregates
    successful = [r for r in results if r["success"]]
    errors = len(results) - len(successful)
    latencies = sorted(r["latency_ms"] for r in successful)
    throttles = sum(1 for r in results if "Throttling" in r.get("error", ""))

    qps = len(results) / elapsed if elapsed > 0 else 0
    avg = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    p50 = compute_percentile(latencies, 50)
    p95 = compute_percentile(latencies, 95)
    p99 = compute_percentile(latencies, 99)
    error_rate = (errors / len(results) * 100) if results else 0

    # Print summary
    print("\n" + "=" * 50)
    print("THROUGHPUT BENCHMARK RESULTS (BUY STACK)")
    print("=" * 50)
    print(f"Total Requests   : {len(results)}")
    print(f"Elapsed Time     : {elapsed:.1f}s")
    print(f"QPS              : {qps:.2f}")
    print(f"Errors           : {errors} ({error_rate:.1f}%)")
    print(f"  Throttled      : {throttles}")
    print(f"Avg Latency      : {avg} ms")
    print(f"p50 Latency      : {p50} ms")
    print(f"p95 Latency      : {p95} ms")
    print(f"p99 Latency      : {p99} ms")
    print("=" * 50 + "\n")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Save per-request details
    detail_file = f"throughput_results_buy_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(detail_file, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_text", "latency_ms", "success", "error"])
        writer.writeheader()
        writer.writerows(results)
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
            timestamp, "buy", len(results), errors,
            round(error_rate, 2), round(qps, 2), avg, p50, p95, p99,
        ])
    print(f"Summary appended to {summary_file}")


if __name__ == "__main__":
    main()
