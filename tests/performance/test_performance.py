"""Performance tests — latency, throughput, concurrency, and memory usage."""

from __future__ import annotations

import concurrent.futures
import statistics
import time
from typing import Any

import pytest

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

P50_THRESHOLD_S = 5.0       # median latency for 10 queries
P95_THRESHOLD_S = 12.0      # 95th-percentile latency for 10 queries
RETRIEVAL_THRESHOLD_S = 0.5  # retrieval-only latency
COLD_START_THRESHOLD_S = 15.0
MEMORY_LIMIT_MB = 2048       # 2 GB
CONCURRENT_WORKERS = 3

BENCHMARK_QUERIES = [
    "What is Python used for?",
    "Explain Docker containers.",
    "What is unit testing?",
    "How does backpropagation work?",
    "What is TDD?",
    "Who created Python?",
    "What is a Dockerfile?",
    "Explain the test pyramid.",
    "What are CNNs?",
    "How does FAISS work?",
]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _run_query(pipeline, question: str) -> dict[str, Any]:
    return pipeline.query(question)


def _percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)


# ---------------------------------------------------------------------------
# Test 1 — P50 end-to-end latency < 5 seconds
# ---------------------------------------------------------------------------

def test_end_to_end_latency_p50(mock_pipeline):
    """Median (P50) end-to-end latency across 10 queries must be < 5 seconds."""
    latencies: list[float] = []
    for q in BENCHMARK_QUERIES:
        t0 = time.perf_counter()
        mock_pipeline.query(q)
        latencies.append(time.perf_counter() - t0)

    p50 = statistics.median(latencies)
    assert p50 < P50_THRESHOLD_S, (
        f"P50 latency {p50:.2f}s exceeds {P50_THRESHOLD_S}s threshold. "
        f"All latencies (s): {[f'{latency:.2f}' for latency in latencies]}"
    )


# ---------------------------------------------------------------------------
# Test 2 — P95 end-to-end latency < 12 seconds
# ---------------------------------------------------------------------------

def test_end_to_end_latency_p95(mock_pipeline):
    """95th-percentile end-to-end latency across 10 queries must be < 12 seconds."""
    latencies: list[float] = []
    for q in BENCHMARK_QUERIES:
        t0 = time.perf_counter()
        mock_pipeline.query(q)
        latencies.append(time.perf_counter() - t0)

    p95 = _percentile(latencies, 95)
    assert p95 < P95_THRESHOLD_S, (
        f"P95 latency {p95:.2f}s exceeds {P95_THRESHOLD_S}s threshold. "
        f"All latencies (s): {[f'{latency:.2f}' for latency in latencies]}"
    )


# ---------------------------------------------------------------------------
# Test 3 — Retrieval-only latency < 500 ms
# ---------------------------------------------------------------------------

def test_retrieval_latency_isolated(mock_retriever):
    """Retrieval step (no LLM) must complete in under 500 ms."""
    query = "Explain the difference between CNN and RNN architectures."
    t0 = time.perf_counter()
    mock_retriever.retrieve_only(query)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert elapsed_ms < 500, (
        f"Retrieval-only latency {elapsed_ms:.1f}ms exceeds 500ms threshold."
    )


# ---------------------------------------------------------------------------
# Test 4 — Concurrent queries complete without errors
# ---------------------------------------------------------------------------

def test_concurrent_queries(mock_pipeline):
    """Three concurrent queries must all complete successfully without raising exceptions."""
    questions = [
        "What is Docker?",
        "Explain neural networks.",
        "What is the test pyramid?",
    ]
    errors: list[str] = []
    results: list[dict] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as pool:
        futures = {pool.submit(_run_query, mock_pipeline, q): q for q in questions}
        for future in concurrent.futures.as_completed(futures):
            question = futures[future]
            try:
                results.append(future.result(timeout=30))
            except Exception as exc:
                errors.append(f"Query '{question}' failed: {exc}")

    assert not errors, "Concurrent query failures:\n" + "\n".join(errors)
    assert len(results) == len(questions), (
        f"Expected {len(questions)} results, got {len(results)}"
    )


# ---------------------------------------------------------------------------
# Test 5 — Memory usage stays under 2 GB across 10 queries
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not PSUTIL_AVAILABLE, reason="psutil not installed")
def test_memory_usage(mock_pipeline):
    """Process RSS memory must not exceed 2 GB during a 10-query run."""
    import os
    process = psutil.Process(os.getpid())
    peak_mb = 0.0

    for q in BENCHMARK_QUERIES:
        mock_pipeline.query(q)
        rss_mb = process.memory_info().rss / (1024 ** 2)
        peak_mb = max(peak_mb, rss_mb)

    assert peak_mb < MEMORY_LIMIT_MB, (
        f"Peak memory usage {peak_mb:.1f} MB exceeds {MEMORY_LIMIT_MB} MB limit."
    )


# ---------------------------------------------------------------------------
# Test 6 — Cold-start latency (first query after fresh pipeline init)
# ---------------------------------------------------------------------------

def test_cold_start_latency(mock_pipeline_factory):
    """First query after loading the pipeline must complete within 15 seconds."""
    pipeline = mock_pipeline_factory()
    t0 = time.perf_counter()
    pipeline.query("What is Python?")
    elapsed = time.perf_counter() - t0
    assert elapsed < COLD_START_THRESHOLD_S, (
        f"Cold-start latency {elapsed:.2f}s exceeds {COLD_START_THRESHOLD_S}s threshold."
    )


# ---------------------------------------------------------------------------
# Test 7 — Latency reported in pipeline output is accurate
# ---------------------------------------------------------------------------

def test_latency_reported_in_output(mock_pipeline):
    """Pipeline output must include latency_ms and it should be a positive float."""
    result = mock_pipeline.query("What is Docker?")
    assert "latency_ms" in result, "Pipeline output missing 'latency_ms' field"
    assert isinstance(result["latency_ms"], (int, float))
    assert result["latency_ms"] > 0, (
        f"latency_ms should be positive, got {result['latency_ms']}"
    )


# ---------------------------------------------------------------------------
# Test 8 — Throughput: 10 sequential queries under 120 seconds total
# ---------------------------------------------------------------------------

def test_sequential_throughput(mock_pipeline):
    """Ten sequential queries must complete in under 120 seconds total."""
    t0 = time.perf_counter()
    for q in BENCHMARK_QUERIES:
        mock_pipeline.query(q)
    total = time.perf_counter() - t0
    assert total < 120, (
        f"10 sequential queries took {total:.1f}s — exceeds 120s budget."
    )
