#!/usr/bin/env python3
"""
Bedrock Knowledge Base Generation Benchmark - Buy Stack

Retrieves context from a Bedrock Knowledge Base and generates answers using
Claude 3 Haiku via InvokeModel. Outputs a CSV compatible with the RAGAS
evaluation pipeline (ragas/evaluate_generation.py), plus a latency CSV for
plotting.

Usage:
    python buy_generation_eval.py --knowledge-base-id <KNOWLEDGE_BASE_ID>
    python buy_generation_eval.py --knowledge-base-id <KNOWLEDGE_BASE_ID> --limit 5
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

# ---------------------------------------------------------------------------
# Generation constants — mirrored from thesis-rag-ingestion-service/generate.py
# ---------------------------------------------------------------------------
GENERATION_MODEL_ID = "global.anthropic.claude-sonnet-4-6"
ANTHROPIC_VERSION = "bedrock-2023-05-31"
MAX_TOKENS = 4098
TEMPERATURE = 0.1

SYSTEM_PROMPT = (
    "You are a strict financial analyst assistant. Answer the user's question using ONLY "
    "the information provided within the <context> tags from SEC 10-K filings. "
    "Do not use any external knowledge or parametric memory. "
    "\n\n"
    "If the <context> does not contain sufficient information to answer the question, "
    "you must reply EXACTLY with: 'The provided context does not contain sufficient "
    "information to answer this question.' Do not attempt to guess or infer missing data."
    "\n\n"
    "When answering, be precise with numbers. If the data is available, briefly cite the "
    "company name and year associated with the figures you provide."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve from Bedrock KB and generate answers for RAGAS evaluation."
    )
    parser.add_argument("--knowledge-base-id", required=True, help="Bedrock Knowledge Base ID")
    parser.add_argument("--region", default="us-east-1", help="AWS region (default: us-east-1)")
    parser.add_argument("--limit", type=int, default=5, help="Number of retrieval results per query (default: 5)")
    parser.add_argument("--dataset", default="./query_dataset.csv", help="Path to query dataset CSV")
    parser.add_argument("--output-dir", default="./ragas", help="Directory to write output CSV")
    parser.add_argument("--query-limit", type=int, default=None, help="Cap on number of queries to process")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Retrieval — same logic as bedrock_kb_benchmark.py
# ---------------------------------------------------------------------------

def extract_chunk_key_from_uri(uri: str) -> str:
    """Extract chunk filename from S3 URI.  e.g. s3://bucket/csv/MMM/MMM_chunk_0001.txt -> MMM_chunk_0001.txt"""
    return uri.split("/")[-1]


def extract_ticker_from_chunk_key(chunk_key: str) -> str:
    """Extract ticker from chunk key.  e.g. MMM_chunk_0001.txt -> MMM"""
    return chunk_key.split("_chunk_")[0] if "_chunk_" in chunk_key else "UNKNOWN"


def retrieve(client, knowledge_base_id: str, query_text: str, limit: int) -> tuple[list[dict[str, Any]], float]:
    """Call Bedrock KB retrieve API and return (results, latency_ms)."""
    start = time.perf_counter()
    response = client.retrieve(
        knowledgeBaseId=knowledge_base_id,
        retrievalQuery={"text": query_text},
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": limit,
                "overrideSearchType": "HYBRID",
            }
        },
    )
    retrieval_latency_ms = (time.perf_counter() - start) * 1000

    results = []
    for item in response.get("retrievalResults", []):
        uri = item.get("location", {}).get("s3Location", {}).get("uri", "")
        chunk_key = extract_chunk_key_from_uri(uri)
        results.append({
            "chunk_key": chunk_key,
            "ticker": extract_ticker_from_chunk_key(chunk_key),
            "chunk_text": item.get("content", {}).get("text", ""),
            "score": item.get("score", 0.0),
        })

    return results, retrieval_latency_ms


# ---------------------------------------------------------------------------
# Generation — mirrored from thesis-rag-ingestion-service/generate.py
# ---------------------------------------------------------------------------

def format_context_for_ragas(result: dict[str, Any], document_type: str = "10-K") -> str:
    """Format a retrieval result into the RAGAS context string format."""
    ticker = result.get("ticker", "UNKNOWN")
    chunk_text = result.get("chunk_text", "")
    return f"[Ticker: {ticker} | Filing: {document_type}]\n\n{chunk_text}"


def build_rag_prompt(query: str, contexts: list[str]) -> tuple[str, str]:
    """Build system and user messages for the generation call."""
    context_blocks = "\n---\n".join(contexts)
    user_message = f"<context>\n{context_blocks}\n</context>\n\nUser Question: {query}"
    return SYSTEM_PROMPT, user_message


def invoke_llm(bedrock_runtime_client, system_prompt: str, user_message: str) -> tuple[str, dict[str, int], float]:
    """Invoke Claude 3 Haiku on Bedrock and return (response_text, usage_dict, latency_ms)."""
    request_body = {
        "anthropic_version": ANTHROPIC_VERSION,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "system": system_prompt,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": user_message}]}
        ],
    }

    start = time.perf_counter()
    response = bedrock_runtime_client.invoke_model(
        modelId=GENERATION_MODEL_ID,
        body=json.dumps(request_body),
        contentType="application/json",
        accept="application/json",
    )
    generation_latency_ms = (time.perf_counter() - start) * 1000

    response_body = json.loads(response["body"].read())
    response_text = response_body["content"][0]["text"]
    usage = response_body.get("usage", {})

    return response_text, {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
    }, generation_latency_ms


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute a percentile from a list of values."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    index = min(int(len(sorted_vals) * pct / 100), len(sorted_vals) - 1)
    return round(sorted_vals[index], 2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.dataset):
        print(f"Error: dataset file not found: {args.dataset}")
        raise SystemExit(1)

    df = pd.read_csv(args.dataset).dropna(subset=["generated_question", "chunk_id"])
    if args.query_limit:
        df = df.head(args.query_limit)

    queries = df.to_dict("records")
    total = len(queries)
    print(f"Loaded {total} queries from {args.dataset}")
    print(f"Knowledge Base ID: {args.knowledge_base_id}")
    print(f"Region: {args.region}, Retrieval limit: {args.limit}\n")

    agent_runtime_client = boto3.client(service_name="bedrock-agent-runtime", region_name=args.region)
    bedrock_runtime_client = boto3.client(service_name="bedrock-runtime", region_name=args.region)

    generation_rows = []
    latency_rows = []
    total_input_tokens = 0
    total_output_tokens = 0

    for i, row in enumerate(queries, start=1):
        query_text = row["generated_question"]
        query_id = row["query_id"]

        try:
            e2e_start = time.perf_counter()

            results, retrieval_latency_ms = retrieve(
                agent_runtime_client, args.knowledge_base_id, query_text, args.limit
            )

            contexts = [format_context_for_ragas(r) for r in results]
            system_prompt, user_message = build_rag_prompt(query_text, contexts)
            response_text, usage, generation_latency_ms = invoke_llm(
                bedrock_runtime_client, system_prompt, user_message
            )

            e2e_latency_ms = (time.perf_counter() - e2e_start) * 1000

            total_input_tokens += usage["input_tokens"]
            total_output_tokens += usage["output_tokens"]

            generation_rows.append({
                "query_id": query_id,
                "user_input": query_text,
                "response": response_text,
                "retrieved_contexts": json.dumps(contexts),
            })

            latency_rows.append({
                "query_id": query_id,
                "retrieval_latency_ms": round(retrieval_latency_ms, 2),
                "generation_latency_ms": round(generation_latency_ms, 2),
                "e2e_latency_ms": round(e2e_latency_ms, 2),
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
            })

        except (ClientError, BotoCoreError) as e:
            print(f"  AWS error on query {i} ({query_id}): {e}", flush=True)
            generation_rows.append({
                "query_id": query_id,
                "user_input": query_text,
                "response": "",
                "retrieved_contexts": json.dumps([]),
            })
            latency_rows.append({
                "query_id": query_id,
                "retrieval_latency_ms": 0.0,
                "generation_latency_ms": 0.0,
                "e2e_latency_ms": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
            })

        if i % 10 == 0 or i == total:
            print(f"Progress: {i}/{total}")

    # Write generation output CSV (RAGAS-compatible format)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    gen_output_path = output_dir / f"generation_output_buy_{timestamp}.csv"
    pd.DataFrame(generation_rows).to_csv(gen_output_path, index=False)

    # Write latency CSV for plotting
    latency_output_path = output_dir / f"generation_latency_buy_{timestamp}.csv"
    pd.DataFrame(latency_rows).to_csv(latency_output_path, index=False)

    # Build summary
    retrieval_latencies = [r["retrieval_latency_ms"] for r in latency_rows if r["e2e_latency_ms"] > 0]
    generation_latencies = [r["generation_latency_ms"] for r in latency_rows if r["e2e_latency_ms"] > 0]
    e2e_latencies = [r["e2e_latency_ms"] for r in latency_rows if r["e2e_latency_ms"] > 0]
    errors = len([r for r in generation_rows if not r["response"]])

    summary = (
        f"GENERATION BENCHMARK SUMMARY (BUY STACK)\n"
        f"{'=' * 50}\n"
        f"Timestamp          : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Queries processed  : {len(generation_rows)}\n"
        f"Errors             : {errors}\n"
        f"Total input tokens : {total_input_tokens:,}\n"
        f"Total output tokens: {total_output_tokens:,}\n"
        f"\nRetrieval Latency:\n"
        f"  Avg : {round(sum(retrieval_latencies) / len(retrieval_latencies), 2) if retrieval_latencies else 0} ms\n"
        f"  p50 : {compute_percentile(retrieval_latencies, 50)} ms\n"
        f"  p95 : {compute_percentile(retrieval_latencies, 95)} ms\n"
        f"  p99 : {compute_percentile(retrieval_latencies, 99)} ms\n"
        f"\nGeneration Latency:\n"
        f"  Avg : {round(sum(generation_latencies) / len(generation_latencies), 2) if generation_latencies else 0} ms\n"
        f"  p50 : {compute_percentile(generation_latencies, 50)} ms\n"
        f"  p95 : {compute_percentile(generation_latencies, 95)} ms\n"
        f"  p99 : {compute_percentile(generation_latencies, 99)} ms\n"
        f"\nEnd-to-End Latency (retrieve + generate):\n"
        f"  Avg : {round(sum(e2e_latencies) / len(e2e_latencies), 2) if e2e_latencies else 0} ms\n"
        f"  p50 : {compute_percentile(e2e_latencies, 50)} ms\n"
        f"  p95 : {compute_percentile(e2e_latencies, 95)} ms\n"
        f"  p99 : {compute_percentile(e2e_latencies, 99)} ms\n"
        f"\nOutput files:\n"
        f"  Generation : {gen_output_path}\n"
        f"  Latency    : {latency_output_path}\n"
        f"{'=' * 50}\n"
        f"\nNext step: python ragas/evaluate_generation.py --input {gen_output_path} --stack buy\n"
    )

    print(f"\n{summary}")

    # Write summary text file
    summary_path = output_dir / f"generation_summary_buy_{timestamp}.txt"
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
