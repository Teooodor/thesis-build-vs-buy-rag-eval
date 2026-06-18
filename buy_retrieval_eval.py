#!/usr/bin/env python3
"""
Bedrock Knowledge Base Benchmark Script - Buy Stack

Evaluates retrieval accuracy and latency of Amazon Bedrock Knowledge Bases
against the same query dataset used by the Build stack (Locust locustfile).

Usage:
    python buy_retrieval_eval.py --knowledge-base-id <KB_ID>
    python buy_retrieval_eval.py --knowledge-base-id <KB_ID> --limit 10 --dataset ./query_dataset.csv
"""

import argparse
import csv
import os
import time
from datetime import datetime
from typing import Any, Dict, List

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Bedrock Knowledge Base retrieval accuracy and latency.")
    parser.add_argument("--knowledge-base-id", required=True, help="Bedrock Knowledge Base ID")
    parser.add_argument("--region", default="us-east-1", help="AWS region (default: us-east-1)")
    parser.add_argument("--limit", type=int, default=5, help="Number of results to retrieve per query (default: 5)")
    parser.add_argument("--dataset", default="./query_dataset.csv", help="Path to query dataset CSV")
    return parser.parse_args()


def extract_chunk_key_from_uri(uri: str) -> str:
    """
    Extract chunk filename from S3 URI.

    Example:
        s3://bucket/csv/MMM/MMM_chunk_0001.txt -> MMM_chunk_0001.txt
    """
    return uri.split("/")[-1]


def retrieve(client, knowledge_base_id: str, query_text: str, limit: int) -> tuple[List[Dict[str, Any]], float]:
    """
    Call Bedrock KB retrieve API and return results with latency.

    Returns:
        Tuple of (results list, latency_ms)
    """
    start = time.perf_counter()
    response = client.retrieve(
        knowledgeBaseId=knowledge_base_id,
        retrievalQuery={"text": query_text},
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": limit,
                "overrideSearchType": "HYBRID"
            }
        },
    )
    latency_ms = (time.perf_counter() - start) * 1000

    results = []
    for item in response.get("retrievalResults", []):
        uri = item.get("location", {}).get("s3Location", {}).get("uri", "")
        results.append({
            "chunk_key": extract_chunk_key_from_uri(uri),
            "chunk_text": item.get("content", {}).get("text", ""),
            "score": item.get("score", 0.0),
        })

    return results, latency_ms


def score_results(results: List[Dict[str, Any]], expected_chunk: str) -> Dict[str, Any]:
    """Compute hit_at_1, hit_at_5, reciprocal_rank, and rank for a single query."""
    hit_at_1 = 0
    hit_at_5 = 0
    reciprocal_rank = 0.0
    rank = -1

    for index, result in enumerate(results):
        if result["chunk_key"] == expected_chunk:
            hit_at_5 = 1
            reciprocal_rank = 1.0 / (index + 1)
            rank = index + 1
            if index == 0:
                hit_at_1 = 1
            break

    return {
        "hit_at_1": hit_at_1,
        "hit_at_5": hit_at_5,
        "reciprocal_rank": reciprocal_rank,
        "rank": rank,
    }


def compute_percentile(values: List[float], pct: float) -> float:
    """Compute a percentile from a sorted list."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    index = int(len(sorted_vals) * pct / 100)
    index = min(index, len(sorted_vals) - 1)
    return round(sorted_vals[index], 2)


def main() -> None:
    args = parse_args()

    # Load dataset
    if not os.path.isfile(args.dataset):
        print(f"Error: dataset file not found: {args.dataset}")
        raise SystemExit(1)

    df = pd.read_csv(args.dataset).dropna(subset=["generated_question", "chunk_id"])
    queries = df.to_dict("records")
    total = len(queries)
    print(f"Loaded {total} queries from {args.dataset}")
    print(f"Knowledge Base ID: {args.knowledge_base_id}")
    print(f"Region: {args.region}, Limit: {args.limit}\n")

    # Create Bedrock client
    client = boto3.client(service_name="bedrock-agent-runtime", region_name=args.region)

    per_query_results = []
    latencies = []

    for i, row in enumerate(queries, start=1):
        query_text = row["generated_question"]
        expected_chunk = row["chunk_id"]

        try:
            results, latency_ms = retrieve(client, args.knowledge_base_id, query_text, args.limit)
            scores = score_results(results, expected_chunk)
            latencies.append(latency_ms)

            per_query_results.append({
                "query": query_text,
                "expected_chunk": expected_chunk,
                "hit_at_1": scores["hit_at_1"],
                "hit_at_5": scores["hit_at_5"],
                "reciprocal_rank": scores["reciprocal_rank"],
                "rank": scores["rank"],
                "latency_ms": round(latency_ms, 2),
                "error": "",
            })

            if i % 10 == 0 or i == total:
                print(f"Progress: {i}/{total}")

        except (ClientError, BotoCoreError) as e:
            print(f"AWS error on query {i}: {e}", flush=True)
            per_query_results.append({
                "query": query_text,
                "expected_chunk": expected_chunk,
                "hit_at_1": 0,
                "hit_at_5": 0,
                "reciprocal_rank": 0.0,
                "rank": -1,
                "latency_ms": 0.0,
                "error": str(e),
            })

    # Compute aggregates
    evaluated = len([r for r in per_query_results if not r["error"]])
    recall_at_1 = sum(r["hit_at_1"] for r in per_query_results) / total
    recall_at_5 = sum(r["hit_at_5"] for r in per_query_results) / total
    mrr = sum(r["reciprocal_rank"] for r in per_query_results) / total
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    p50 = compute_percentile(latencies, 50)
    p95 = compute_percentile(latencies, 95)
    p99 = compute_percentile(latencies, 99)

    # Print summary
    print("\n" + "=" * 50)
    print("BEDROCK KB BENCHMARK RESULTS (BUY STACK)")
    print("=" * 50)
    print(f"Total Queries         : {total}")
    print(f"Successfully Evaluated: {evaluated}")
    print(f"Recall@1              : {recall_at_1:.4f} ({recall_at_1 * 100:.2f}%)")
    print(f"Recall@5              : {recall_at_5:.4f} ({recall_at_5 * 100:.2f}%)")
    print(f"MRR                   : {mrr:.4f}")
    print(f"Avg Latency           : {avg_latency} ms")
    print(f"p50 Latency           : {p50} ms")
    print(f"p95 Latency           : {p95} ms")
    print(f"p99 Latency           : {p99} ms")
    print("=" * 50 + "\n")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Append to shared metrics history (same format as locustfile, with stack column)
    summary_file = "rag_metrics_history.csv"
    file_exists = os.path.isfile(summary_file)
    with open(summary_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Stack", "Total Queries", "Recall@1", "Recall@5", "MRR", "Avg Latency (ms)", "p50 (ms)", "p95 (ms)", "p99 (ms)"])
        writer.writerow([
            timestamp, "buy", total,
            round(recall_at_1, 4), round(recall_at_5, 4), round(mrr, 4),
            avg_latency, p50, p95, p99,
        ])
    print(f"Summary appended to {summary_file}")

    # Save per-query breakdown
    detail_file = f"bedrock_kb_query_details_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(detail_file, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "expected_chunk", "hit_at_1", "hit_at_5", "reciprocal_rank", "rank", "latency_ms", "error"])
        writer.writeheader()
        writer.writerows(per_query_results)
    print(f"Per-query details saved to {detail_file}")


if __name__ == "__main__":
    main()
