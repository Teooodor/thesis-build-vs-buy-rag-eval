import threading
import queue
import json

import pandas as pd
import csv
import os
from datetime import datetime
from pathlib import Path
from locust import HttpUser, task, between, events

_query_queue = queue.Queue()
_lock = threading.Lock()
total_queries_evaluated = 0
generation_rows = []
latency_rows = []

# Load the dataset and enqueue all queries
try:
    df = pd.read_csv('./query_dataset.csv').dropna(subset=['generated_question', 'chunk_id'])
    query_dataset = df.to_dict('records')
    for row in query_dataset:
        _query_queue.put(row)
    print(f"Loaded {len(query_dataset)} queries into queue.")
except FileNotFoundError:
    print("Error: query_dataset.csv not found.")
    query_dataset = []


def compute_percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    index = min(int(len(sorted_vals) * pct / 100), len(sorted_vals) - 1)
    return round(sorted_vals[index], 2)


class RagGenerationUser(HttpUser):
    wait_time = between(0.1, 0.3)

    @task
    def generate_and_collect(self):
        global total_queries_evaluated, generation_rows, latency_rows

        try:
            row = _query_queue.get_nowait()
        except queue.Empty:
            self.environment.runner.quit()
            return

        query_text = row['generated_question']
        query_id = row.get('query_id', '')
        payload = {"query": query_text}

        try:
            with self.client.post(
                    "/generate",
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    catch_response=True,
                    name="POST /generate",
                    timeout=300.0
            ) as response:
                if response.status_code == 200:
                    try:
                        data = response.json()
                        latency_ms = response.elapsed.total_seconds() * 1000
                        metadata = data.get("metadata", {})

                        with _lock:
                            total_queries_evaluated += 1
                            generation_rows.append({
                                "query_id": query_id,
                                "user_input": data.get("user_input", query_text),
                                "response": data.get("response", ""),
                                "retrieved_contexts": json.dumps(data.get("retrieved_contexts", [])),
                            })
                            latency_rows.append({
                                "query_id": query_id,
                                "latency_ms": round(latency_ms, 2),
                                "input_tokens": metadata.get("input_tokens", 0),
                                "output_tokens": metadata.get("output_tokens", 0),
                            })

                        response.success()

                    except ValueError:
                        response.failure("Failed to parse JSON")
                        with _lock:
                            total_queries_evaluated += 1
                            generation_rows.append({
                                "query_id": query_id,
                                "user_input": query_text,
                                "response": "",
                                "retrieved_contexts": json.dumps([]),
                            })
                            latency_rows.append({
                                "query_id": query_id,
                                "latency_ms": round(response.elapsed.total_seconds() * 1000, 2),
                                "input_tokens": 0,
                                "output_tokens": 0,
                            })
                else:
                    response.failure(f"HTTP Error: {response.status_code}")
                    with _lock:
                        total_queries_evaluated += 1
                        generation_rows.append({
                            "query_id": query_id,
                            "user_input": query_text,
                            "response": "",
                            "retrieved_contexts": json.dumps([]),
                        })
                        latency_rows.append({
                            "query_id": query_id,
                            "latency_ms": round(response.elapsed.total_seconds() * 1000, 2),
                            "input_tokens": 0,
                            "output_tokens": 0,
                        })
        except Exception as e:
            print(f"Connection/timeout error on {query_id}: {e}")
            with _lock:
                total_queries_evaluated += 1
                generation_rows.append({
                    "query_id": query_id,
                    "user_input": query_text,
                    "response": "",
                    "retrieved_contexts": json.dumps([]),
                })
                latency_rows.append({
                    "query_id": query_id,
                    "latency_ms": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                })


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    if total_queries_evaluated == 0:
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("./ragas")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write RAGAS-compatible generation CSV
    gen_path = output_dir / f"generation_output_build_{timestamp}.csv"
    pd.DataFrame(generation_rows).to_csv(gen_path, index=False)

    # Write latency CSV
    latency_path = output_dir / f"generation_latency_build_{timestamp}.csv"
    pd.DataFrame(latency_rows).to_csv(latency_path, index=False)

    # Compute stats
    latencies = [r["latency_ms"] for r in latency_rows]
    total_input = sum(r["input_tokens"] for r in latency_rows)
    total_output = sum(r["output_tokens"] for r in latency_rows)
    errors = len([r for r in generation_rows if not r["response"]])

    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0
    p50 = compute_percentile(latencies, 50)
    p95 = compute_percentile(latencies, 95)
    p99 = compute_percentile(latencies, 99)

    summary = (
        f"GENERATION BENCHMARK SUMMARY (BUILD STACK)\n"
        f"{'=' * 50}\n"
        f"Timestamp          : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Queries processed  : {total_queries_evaluated}\n"
        f"Errors             : {errors}\n"
        f"Total input tokens : {total_input:,}\n"
        f"Total output tokens: {total_output:,}\n"
        f"\nLatency:\n"
        f"  Avg : {avg_latency} ms\n"
        f"  p50 : {p50} ms\n"
        f"  p95 : {p95} ms\n"
        f"  p99 : {p99} ms\n"
        f"\nOutput files:\n"
        f"  Generation : {gen_path}\n"
        f"  Latency    : {latency_path}\n"
        f"{'=' * 50}\n"
        f"\nNext step: python ragar_quality_eval.py --input {gen_path} --stack build\n"
    )

    print(f"\n{summary}")

    # Write summary text file
    summary_path = output_dir / f"generation_summary_build_{timestamp}.txt"
    with open(summary_path, "w") as f:
        f.write(summary)

    print(f"Summary saved to {summary_path}")
