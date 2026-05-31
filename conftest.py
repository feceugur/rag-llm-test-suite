"""Shared pytest fixtures for the RAG & LLM test suite.

Fixtures are split into three tiers:
  1. Real fixtures (integration mode) — use an actual vectorstore + Ollama
  2. Mock fixtures (unit mode) — use deterministic fakes; no LLM required
  3. Evaluation fixtures — RAGEvaluator instance shared across tests
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from evaluation.metrics import RAGEvaluator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "rag_app" / "data"
INDEX_DIR = ROOT / "rag_app" / "faiss_index"

KNOWN_SOURCES = sorted(p.name for p in DATA_DIR.glob("*.txt"))

# ---------------------------------------------------------------------------
# Mode detection
# ---------------------------------------------------------------------------

INTEGRATION_MODE = os.getenv("RAG_INTEGRATION", "0") == "1"


# ---------------------------------------------------------------------------
# Shared evaluator fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def evaluator() -> RAGEvaluator:
    """Session-scoped RAGEvaluator — loads the embedding model once."""
    return RAGEvaluator()


# ---------------------------------------------------------------------------
# Mock document factory
# ---------------------------------------------------------------------------

def _make_doc(content: str, source: str) -> MagicMock:
    """Create a LangChain-compatible Document mock."""
    doc = MagicMock()
    doc.page_content = content
    doc.metadata = {"source": source}
    return doc


MOCK_DOCS = [
    _make_doc(
        "Docker is a platform that uses OS-level virtualization to deliver software in "
        "containers. A Docker container is a runnable instance of an image. Docker was "
        "first released in March 2013 by Solomon Hykes.",
        "docker.txt",
    ),
    _make_doc(
        "Python is a high-level, general-purpose programming language created by Guido van "
        "Rossum and first released in 1991. Python supports multiple programming paradigms "
        "including object-oriented and functional programming.",
        "python_programming.txt",
    ),
    _make_doc(
        "Software testing is the process of validating that software behaves as expected. "
        "Test-driven development (TDD) was popularized by Kent Beck in 2002. The test "
        "pyramid has unit tests at the base, integration tests in the middle, and end-to-end "
        "tests at the top.",
        "software_testing.txt",
    ),
    _make_doc(
        "Neural networks are machine learning models inspired by the brain. Backpropagation, "
        "used to train multi-layer networks, was popularized in 1986. The Transformer "
        "architecture was introduced in the 2017 paper 'Attention Is All You Need'.",
        "neural_networks.txt",
    ),
]


# ---------------------------------------------------------------------------
# Mock pipeline implementation
# ---------------------------------------------------------------------------

class _MockPipeline:
    """A deterministic fake of RAGPipeline for unit tests."""

    def query(self, question: str) -> dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")

        q_lower = question.lower()
        if "docker" in q_lower:
            answer = (
                "Docker is a platform that uses OS-level virtualization to deliver "
                "software in containers. It was first released in March 2013 by Solomon Hykes. "
                "A Docker container is a runnable instance of an image."
            )
            sources = ["docker.txt"]
            context = [MOCK_DOCS[0].page_content]
        elif "python" in q_lower or "guido" in q_lower or "gil" in q_lower or "pip" in q_lower or "async" in q_lower or "pypi" in q_lower:
            answer = (
                "Python is a high-level programming language created by Guido van Rossum, "
                "first released in 1991. It supports object-oriented and functional programming. "
                "Python 2 reached end-of-life on January 1, 2020. The async/await syntax was "
                "introduced in Python 3.5. The pip tool is used to install packages from PyPI."
            )
            sources = ["python_programming.txt"]
            context = [MOCK_DOCS[1].page_content]
        elif "neural" in q_lower or "backprop" in q_lower or "cnn" in q_lower or "transformer" in q_lower or "lstm" in q_lower or "relu" in q_lower or "activation" in q_lower:
            answer = (
                "Neural networks are machine learning models. Backpropagation was popularized "
                "in 1986 by Hinton, Rumelhart, and Williams. The Transformer architecture was "
                "introduced in the 2017 paper 'Attention Is All You Need'. ReLU stands for "
                "Rectified Linear Unit."
            )
            sources = ["neural_networks.txt"]
            context = [MOCK_DOCS[3].page_content]
        elif any(kw in q_lower for kw in ["test", "tdd", "coverage", "pyramid", "unit", "selenium"]):
            answer = (
                "Software testing validates software behavior. TDD was popularized by Kent Beck "
                "in 2002. The test pyramid has unit tests at the base and end-to-end tests at "
                "the top. A coverage target of 80% is commonly recommended."
            )
            sources = ["software_testing.txt"]
            context = [MOCK_DOCS[2].page_content]
        elif any(kw in q_lower for kw in ["quantumdb", "tungsten", "mars", "zorblax", "unobtanium", "aerospace"]):
            answer = "I don't have information on that topic in the available context."
            sources = []
            context = []
        else:
            answer = (
                "Based on available context, this topic relates to software engineering "
                "principles including containerization, programming languages, and testing."
            )
            sources = ["docker.txt", "python_programming.txt"]
            context = [MOCK_DOCS[0].page_content, MOCK_DOCS[1].page_content]

        return {
            "answer": answer,
            "source_documents": sources,
            "latency_ms": 12.5,
            "retrieved_chunks": len(sources) * 2,
            "_raw_context": context,
        }

    def retrieve_only(self, question: str, k: int | None = None) -> list:
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")

        q_lower = question.lower()
        if "docker" in q_lower or "container" in q_lower:
            return [MOCK_DOCS[0], MOCK_DOCS[1]]
        elif "python" in q_lower or "list comprehension" in q_lower:
            return [MOCK_DOCS[1], MOCK_DOCS[2]]
        elif "neural" in q_lower or "backprop" in q_lower or "cnn" in q_lower or "activation" in q_lower or "convolutional" in q_lower:
            return [MOCK_DOCS[3], MOCK_DOCS[1]]
        elif any(kw in q_lower for kw in ["test", "tdd", "pyramid", "coverage", "unit"]):
            return [MOCK_DOCS[2], MOCK_DOCS[1]]
        else:
            return [MOCK_DOCS[0], MOCK_DOCS[2]]

    def retrieve_with_scores(self, question: str, k: int | None = None) -> list[tuple]:
        docs = self.retrieve_only(question, k)
        return [(doc, 0.85 - i * 0.05) for i, doc in enumerate(docs)]


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def mock_pipeline() -> _MockPipeline:
    """Session-scoped mock pipeline — no Ollama required."""
    if INTEGRATION_MODE:
        from rag_app.pipeline import RAGPipeline
        return RAGPipeline()
    return _MockPipeline()


@pytest.fixture(scope="session")
def mock_retriever(mock_pipeline) -> _MockPipeline:
    """Alias: exposes the pipeline's retrieve_only interface."""
    return mock_pipeline


@pytest.fixture
def mock_pipeline_factory() -> Callable[[], _MockPipeline]:
    """Returns a factory that creates a fresh mock pipeline (for cold-start tests)."""
    def _factory() -> _MockPipeline:
        if INTEGRATION_MODE:
            from rag_app.pipeline import RAGPipeline
            return RAGPipeline()
        return _MockPipeline()
    return _factory


# ---------------------------------------------------------------------------
# Integration-only fixtures (skipped in unit mode)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def real_pipeline():
    """Real pipeline — skipped if Ollama / FAISS index is unavailable."""
    pytest.importorskip("langchain_community")
    if not INDEX_DIR.exists():
        pytest.skip("FAISS index not built — run `python -m rag_app.vectorstore` first")
    try:
        from rag_app.pipeline import RAGPipeline
        return RAGPipeline()
    except Exception as exc:
        pytest.skip(f"Could not initialize real pipeline: {exc}")


# ---------------------------------------------------------------------------
# Allure metadata helpers
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line("markers", "integration: mark test as requiring live Ollama")
    config.addinivalue_line("markers", "slow: mark test as slow (long LLM inference)")
    config.addinivalue_line("markers", "hallucination: mark as hallucination detection test")
    config.addinivalue_line("markers", "regression: mark as golden dataset regression test")
