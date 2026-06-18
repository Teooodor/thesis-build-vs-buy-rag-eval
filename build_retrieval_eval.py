import threading
import queue

import pandas as pd
import csv
import os
from datetime import datetime
from locust import HttpUser, task, between, events

_query_queue = queue.Queue()
_lock = threading.Lock()
total_queries_evaluated = 0
total_hits_at_1 = 0
total_hits_at_5 = 0
total_mrr_sum = 0.0
per_query_results = []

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


class RagAccuracyUser(HttpUser):
    wait_time = between(0.1, 0.3)

    @task
    def retrieve_and_score(self):
        global total_queries_evaluated, total_hits_at_1, total_hits_at_5, total_mrr_sum, per_query_results

        # Get next query; stop when queue is empty
        try:
            row = _query_queue.get_nowait()
        except queue.Empty:
            self.environment.runner.quit()
            return

        query_text = row['generated_question']
        expected_chunk = row['chunk_id']
        payload = {"query": query_text}

        with self.client.post(
                "/retrieve",
                json=payload,
                headers={"Content-Type": "application/json"},
                catch_response=True,
                name="POST /retrieve",
                timeout=300.0
        ) as response:

            if response.status_code == 200:
                try:
                    data = response.json()
                    results = data.get("results", [])

                    hit_at_1 = 0
                    hit_at_5 = 0
                    reciprocal_rank = 0.0

                    for index, result in enumerate(results):
                        if result.get("chunk_key") == expected_chunk:
                            hit_at_5 = 1
                            reciprocal_rank = 1.0 / (index + 1)
                            if index == 0:
                                hit_at_1 = 1
                            break

                    latency_ms = response.elapsed.total_seconds() * 1000

                    with _lock:
                        total_queries_evaluated += 1
                        total_hits_at_1 += hit_at_1
                        total_hits_at_5 += hit_at_5
                        total_mrr_sum += reciprocal_rank
                        per_query_results.append({
                            "query": query_text,
                            "expected_chunk": expected_chunk,
                            "hit_at_1": hit_at_1,
                            "hit_at_5": hit_at_5,
                            "reciprocal_rank": reciprocal_rank,
                            "rank": int(1 / reciprocal_rank) if reciprocal_rank > 0 else -1,
                            "latency_ms": round(latency_ms, 2),
                        })

                    response.success()

                except ValueError:
                    response.failure("Failed to parse JSON")
            else:
                response.failure(f"HTTP Error: {response.status_code}")


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    if total_queries_evaluated > 0:
        recall_at_1 = total_hits_at_1 / total_queries_evaluated
        recall_at_5 = total_hits_at_5 / total_queries_evaluated
        final_mrr = total_mrr_sum / total_queries_evaluated

        print("\n" + "="*40)
        print("RAG ACCURACY METRICS")
        print("="*40)
        print(f"Total Queries Processed : {total_queries_evaluated}")
        print(f"Recall@1                : {recall_at_1:.4f} ({(recall_at_1*100):.2f}%)")
        print(f"Recall@5                : {recall_at_5:.4f} ({(recall_at_5*100):.2f}%)")
        print(f"Mean Reciprocal Rank    : {final_mrr:.4f}")
        print("="*40 + "\n")

        # Save summary to CSV for historical tracking
        summary_file = "rag_metrics_history.csv"
        file_exists = os.path.isfile(summary_file)

        with open(summary_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(["Timestamp", "Total Queries", "Recall@1", "Recall@5", "MRR"])
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                total_queries_evaluated,
                round(recall_at_1, 4),
                round(recall_at_5, 4),
                round(final_mrr, 4)
            ])

        print(f"Summary appended to {summary_file}")

        # Save per-query breakdown for failure analysis
        detail_file = f"rag_query_details_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        with open(detail_file, mode='w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=["query", "expected_chunk", "hit_at_1", "hit_at_5", "reciprocal_rank", "rank", "latency_ms"])
            writer.writeheader()
            writer.writerows(per_query_results)

        print(f"Per-query details saved to {detail_file}")
