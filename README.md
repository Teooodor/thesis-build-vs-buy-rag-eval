# Thesis Evaluation: Build vs. Buy RAG Architecture

This repository contains the evaluation artifacts for the Master's thesis Infrastructure Decisions for Production RAG Systems. It includes the complete SEC 10-K factual dataset (query-chunk pairs) and the benchmarking scripts used to evaluate the custom-orchestrated ("Build") and managed ("Buy") RAG pipelines.

## Repository Structure

The benchmarking suite is divided symmetrically between the two architectures across three evaluation areas: Retrieval Accuracy, Generation Quality, and System Throughput.

### 1. Retrieval Accuracy & Latency
These scripts evaluate purely the vector retrieval phase, calculating **Recall@1, Recall@5, and Mean Reciprocal Rank (MRR)**.
* `buy_retrieval_eval.py`: Tests the Amazon Bedrock Knowledge Base hybrid retrieval.
* `build_retrieval_eval.py`: Tests the custom pipeline via a Locust HTTP load script.

### 2. Generation Quality
These scripts query the respective architectures and pass the retrieved context to the LLM (Claude) for final answer generation. 
* `buy_generation_eval.py`: Triggers retrieval and generation for the managed Bedrock stack.
* `build_generation_eval.py`: Triggers retrieval and generation for the custom stack via Locust.
* `ragas_quality_eval.py`: Ingests the outputs from the two scripts above and utilizes the RAGAS framework to calculate **Faithfulness** and **Answer Relevancy**.

### 3. System Throughput
These scripts fire parallelized requests to evaluate queue handling, calculating **Queries Per Second (QPS), Throttling Errors, and p50/p95/p99 Latencies**.
* `buy_throughput_eval.py`: Tests the Bedrock API under load via ThreadPool concurrency.
* `build_throughput_eval.py`: Tests the custom API under load via Locust headless users.

## Data
* `query_dataset.csv`: The ground-truth dataset used for accuracy and generation quality.
* `throughput_dataset.csv`: The dataset utilized strictly for sustained load testing.
