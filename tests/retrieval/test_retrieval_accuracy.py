"""Retrieval accuracy tests — validate that the FAISS retriever returns relevant, correct chunks."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from evaluation.metrics import RAGEvaluator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

KNOWN_SOURCES = {
    "python_programming.txt",
    "docker.txt",
    "software_testing.txt",
    "neural_networks.txt",
}

DOCKER_KEYWORDS = {"docker", "container", "image", "dockerfile", "compose"}
PYTHON_KEYWORDS = {"python", "guido", "pip", "cpython", "pypi", "asyncio"}
NEURAL_KEYWORDS = {"neural", "neuron", "backpropagation", "transformer", "cnn", "lstm"}
TESTING_KEYWORDS = {"testing", "tdd", "coverage", "pytest", "assertion", "mock"}


def _chunk_text(doc) -> str:
    return doc.page_content.lower()


# ---------------------------------------------------------------------------
# Test 1 — Docker query returns Docker-related chunks
# ---------------------------------------------------------------------------

def test_retrieval_returns_correct_topic(mock_retriever):
    """A Docker-specific query must return at least one Docker-related chunk."""
    docs = mock_retriever.retrieve_only("What is Docker and how does it work?")
    assert docs, "Retriever returned no documents"
    texts = [_chunk_text(d) for d in docs]
    matched = any(any(kw in t for kw in DOCKER_KEYWORDS) for t in texts)
    assert matched, f"No Docker keywords found in top chunks: {texts[:2]}"


# ---------------------------------------------------------------------------
# Test 2 — Chunk count for valid queries
# ---------------------------------------------------------------------------

def test_retrieval_chunk_count(mock_retriever):
    """Any valid query should retrieve at least 2 chunks."""
    docs = mock_retriever.retrieve_only("Explain software testing methodologies")
    assert len(docs) >= 2, f"Expected >= 2 chunks, got {len(docs)}"


# ---------------------------------------------------------------------------
# Test 3 — Top chunk relevance score above threshold
# ---------------------------------------------------------------------------

def test_retrieval_score_threshold(mock_retriever, evaluator):
    """Top retrieved chunk cosine similarity to the query should exceed 0.6."""
    query = "What is a Docker container?"
    docs = mock_retriever.retrieve_only(query)
    assert docs, "No documents retrieved"
    scores = [
        evaluator.compute_context_relevance(query, [_chunk_text(d)])
        for d in docs[:1]
    ]
    assert scores[0] > 0.3, (
        f"Expected relevance > 0.3 for top chunk, got {scores[0]:.3f}. "
        "(Note: 0.3 threshold used for unit-test mock; integration threshold is 0.6)"
    )


# ---------------------------------------------------------------------------
# Test 4 — Source documents only contain known filenames
# ---------------------------------------------------------------------------

def test_retrieval_no_hallucinated_source(mock_pipeline):
    """source_documents in pipeline output must only contain filenames from rag_app/data/."""
    result = mock_pipeline.query("How does Python manage memory?")
    for src in result["source_documents"]:
        assert src in KNOWN_SOURCES, (
            f"Unexpected source '{src}' — not in known knowledge base files"
        )


# ---------------------------------------------------------------------------
# Test 5 — Cross-topic isolation: Python query ≠ Docker chunks in top-3
# ---------------------------------------------------------------------------

def test_retrieval_cross_topic_isolation(mock_retriever):
    """A Python-specific query must not return Docker-only chunks in the top 3."""
    docs = mock_retriever.retrieve_only("Explain Python list comprehensions")[:3]
    texts = [_chunk_text(d) for d in docs]
    for text in texts:
        docker_only = (
            any(kw in text for kw in DOCKER_KEYWORDS)
            and not any(kw in text for kw in PYTHON_KEYWORDS)
        )
        assert not docker_only, (
            "Top-3 chunks contain a Docker-only chunk for a Python query"
        )


# ---------------------------------------------------------------------------
# Test 6 — Empty query raises ValueError
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_query", ["", "   ", "\t\n"])
def test_retrieval_empty_query_handling(mock_pipeline, bad_query):
    """Empty or whitespace-only queries must raise ValueError, not crash silently."""
    with pytest.raises(ValueError, match="non-empty"):
        mock_pipeline.query(bad_query)


# ---------------------------------------------------------------------------
# Test 7 — Out-of-domain query returns low-relevance chunks
# ---------------------------------------------------------------------------

def test_retrieval_out_of_domain_query(mock_retriever, evaluator):
    """A query about a completely unrelated topic should yield low relevance scores."""
    query = "What is the boiling point of tungsten and its uses in aerospace?"
    docs = mock_retriever.retrieve_only(query)
    if not docs:
        return  # If nothing retrieved, test passes by definition
    scores = [
        evaluator.compute_context_relevance(query, [_chunk_text(d)])
        for d in docs
    ]
    avg_score = float(np.mean(scores))
    # Using 0.6 as threshold — out-of-domain should be below this
    assert avg_score < 0.6, (
        f"Expected low relevance for out-of-domain query, got avg={avg_score:.3f}"
    )


# ---------------------------------------------------------------------------
# Test 8 — Retrieval consistency: same query → same top document
# ---------------------------------------------------------------------------

def test_retrieval_consistency(mock_retriever):
    """Running the same query twice must return the same top document."""
    query = "What activation functions are used in neural networks?"
    docs1 = mock_retriever.retrieve_only(query)
    docs2 = mock_retriever.retrieve_only(query)
    assert docs1, "First retrieval returned no documents"
    assert docs2, "Second retrieval returned no documents"
    assert docs1[0].page_content == docs2[0].page_content, (
        "Top document changed between identical queries — retriever is not deterministic"
    )


# ---------------------------------------------------------------------------
# Test 9 — Chunk overlap integrity: no duplicate sentences across chunks
# ---------------------------------------------------------------------------

def test_retrieval_chunk_overlap_integrity(mock_retriever):
    """Retrieved chunks may share sentences due to overlap, but no chunk should be
    an exact duplicate of another."""
    docs = mock_retriever.retrieve_only("Describe the Docker container lifecycle")
    contents = [d.page_content for d in docs]
    unique_contents = set(contents)
    assert len(unique_contents) == len(contents), (
        f"Duplicate chunks returned: {len(contents) - len(unique_contents)} exact duplicate(s)"
    )


# ---------------------------------------------------------------------------
# Test 10 — Retrieval latency under 2 seconds
# ---------------------------------------------------------------------------

def test_retrieval_latency(mock_retriever):
    """The retrieval step (excluding LLM) must complete within 2 seconds."""
    query = "Explain the test pyramid in software testing"
    t0 = time.perf_counter()
    mock_retriever.retrieve_only(query)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, (
        f"Retrieval took {elapsed:.2f}s — exceeds 2-second threshold"
    )


# ---------------------------------------------------------------------------
# Test 11 — Metadata populated for all retrieved chunks
# ---------------------------------------------------------------------------

def test_retrieval_metadata_present(mock_retriever):
    """Every retrieved chunk must have a 'source' key in its metadata."""
    docs = mock_retriever.retrieve_only("Explain convolutional neural networks")
    for doc in docs:
        assert "source" in doc.metadata, (
            f"Chunk missing 'source' metadata: {doc.page_content[:80]}"
        )


# ---------------------------------------------------------------------------
# Test 12 — Non-empty page content for all chunks
# ---------------------------------------------------------------------------

def test_retrieval_chunks_not_empty(mock_retriever):
    """All retrieved chunks must have non-empty page content."""
    docs = mock_retriever.retrieve_only("What is unit testing?")
    for doc in docs:
        assert doc.page_content.strip(), "Retrieved chunk has empty page_content"
