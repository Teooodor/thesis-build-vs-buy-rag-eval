#!/usr/bin/env python3
"""
RAGAS Generation Quality Evaluation

Evaluates generation quality of Build and Buy RAG pipelines using RAGAS metrics:
- Faithfulness: is the answer grounded in the retrieved contexts?
- AnswerRelevancy: does the answer address the question?

Reads a pipeline generation output CSV and produces per-query scores + aggregated summary.

Usage:
    python ragas_quality_eval.py --input generation_output_build_20260402.csv --stack build
    python ragas_quality_eval.py --input generation_output_buy_20260402.csv --stack buy
    python ragas_quality_eval.py --input generation_output_build_20260402.csv --stack build --limit 5
"""

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from langchain_aws import ChatBedrock, BedrockEmbeddings
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics._answer_relevance import AnswerRelevancy
from ragas.metrics._faithfulness import Faithfulness


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAGAS generation quality evaluation.")
    parser.add_argument("--input", required=True, help="Path to generation output CSV")
    parser.add_argument("--stack", required=True, choices=["build", "buy"], help="Pipeline stack name")
    parser.add_argument("--region", default="us-east-1", help="AWS region (default: us-east-1)")
    parser.add_argument("--limit", type=int, default=None, help="Limit evaluation to first N rows")
    return parser.parse_args()


def load_generation_data(csv_path: str, limit: int | None = None) -> list[dict]:
    """Load generation output CSV and parse JSON-encoded retrieved_contexts.

    Rows with empty or NaN responses are skipped (error rows from failed requests).
    """
    df = pd.read_csv(csv_path)
    if limit:
        df = df.head(limit)

    rows = []
    skipped = []
    for _, row in df.iterrows():
        if pd.isna(row["response"]) or str(row["response"]).strip() == "":
            skipped.append(row["query_id"])
            continue
        rows.append({
            "query_id": row["query_id"],
            "user_input": row["user_input"],
            "response": row["response"],
            "retrieved_contexts": json.loads(row["retrieved_contexts"]),
        })

    if skipped:
        print(f"Skipped {len(skipped)} error rows (empty response): {', '.join(skipped)}")

    return rows


def build_evaluation_dataset(rows: list[dict]) -> EvaluationDataset:
    """Convert loaded rows into a RAGAS EvaluationDataset."""
    samples = []
    for row in rows:
        samples.append(SingleTurnSample(
            user_input=row["user_input"],
            response=row["response"],
            retrieved_contexts=row["retrieved_contexts"],
        ))
    return EvaluationDataset(samples=samples)


def init_ragas_models(region: str) -> tuple[LangchainLLMWrapper, LangchainEmbeddingsWrapper]:
    """Initialize Bedrock LLM and embeddings wrapped for RAGAS."""
    langchain_llm = ChatBedrock(
        model_id="global.anthropic.claude-sonnet-4-6",
        region_name=region,
        max_tokens=4096,
        model_kwargs={"temperature": 0.0},
    )
    langchain_embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        region_name=region,
    )
    return (
        LangchainLLMWrapper(langchain_llm),
        LangchainEmbeddingsWrapper(langchain_embeddings),
    )


def run_evaluation(dataset: EvaluationDataset, llm: LangchainLLMWrapper, embeddings: LangchainEmbeddingsWrapper) -> pd.DataFrame:
    """Run RAGAS evaluate and return results DataFrame."""
    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
    ]
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
    )
    return result.to_pandas()


def save_results(results_df: pd.DataFrame, rows: list[dict], stack: str, base_dir: Path) -> None:
    """Save per-query detail CSV and append aggregate summary to history."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Add query_id back to results
    results_df.insert(0, "query_id", [r["query_id"] for r in rows])

    # Per-query detail file
    detail_file = base_dir / f"generation_eval_details_{stack}_{timestamp}.csv"
    results_df.to_csv(detail_file, index=False)
    print(f"Per-query details saved to {detail_file}")

    # Compute aggregates over metric columns only
    metric_cols = [c for c in results_df.columns if c not in ["query_id", "user_input", "response", "retrieved_contexts"]]
    aggregates = {col: round(results_df[col].mean(), 4) for col in metric_cols}

    # Append to shared history
    history_file = base_dir / "generation_eval_metrics_history.csv"
    file_exists = history_file.is_file()
    with open(history_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Stack", "Total Queries"] + metric_cols)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            stack,
            len(results_df),
        ] + [aggregates[col] for col in metric_cols])
    print(f"Summary appended to {history_file}")

    # Print summary
    print(f"\n{'=' * 50}")
    print(f"RAGAS GENERATION EVALUATION ({stack.upper()} STACK)")
    print(f"{'=' * 50}")
    print(f"Total Queries: {len(results_df)}")
    for col, val in aggregates.items():
        print(f"  {col:30s}: {val:.4f}")
    print(f"{'=' * 50}\n")


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent

    print("Loading generation data...")
    rows = load_generation_data(args.input, args.limit)
    print(f"Loaded {len(rows)} samples from {args.input}")

    print("Building RAGAS evaluation dataset...")
    dataset = build_evaluation_dataset(rows)

    print("Initializing Bedrock models...")
    llm, embeddings = init_ragas_models(args.region)

    print("Running RAGAS evaluation (this may take several minutes)...")
    results_df = run_evaluation(dataset, llm, embeddings)

    save_results(results_df, rows, args.stack, base_dir)


if __name__ == "__main__":
    main()
