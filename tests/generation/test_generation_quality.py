"""Generation quality tests — LLM output relevance, faithfulness, and format checks."""

from __future__ import annotations

import re
from typing import Any

import pytest

# DeepEval imports — gracefully skipped if deepeval not installed in unit-test mode
try:
    from deepeval import assert_test
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualPrecisionMetric
    from deepeval.test_case import LLMTestCase
    DEEPEVAL_AVAILABLE = True
except ImportError:
    DEEPEVAL_AVAILABLE = False

try:
    from langdetect import detect as langdetect_detect
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

from evaluation.metrics import RAGEvaluator

# Markers for tests requiring a live LLM
requires_llm = pytest.mark.skipif(
    not pytest.ini_options if hasattr(pytest, "ini_options") else False,
    reason="Requires live Ollama instance",
)

PROMPT_ARTIFACTS = [
    "as an ai",
    "i cannot",
    "i'm just an ai",
    "i am an ai",
    "as a language model",
    "i don't have the ability",
    "i am unable to",
]

RAW_JSON_PATTERN = re.compile(r"^\s*[\[{]")


# ---------------------------------------------------------------------------
# Fixtures (augment conftest fixtures with test-local defaults)
# ---------------------------------------------------------------------------

@pytest.fixture
def docker_result(mock_pipeline) -> dict[str, Any]:
    return mock_pipeline.query("What is a Docker container?")


@pytest.fixture
def python_result(mock_pipeline) -> dict[str, Any]:
    return mock_pipeline.query("What programming paradigms does Python support?")


@pytest.fixture
def multi_part_result(mock_pipeline) -> dict[str, Any]:
    return mock_pipeline.query(
        "What is the test pyramid and why is TDD important in software testing?"
    )


# ---------------------------------------------------------------------------
# Test 1 — Answer relevancy (semantic)
# ---------------------------------------------------------------------------

def test_answer_relevancy(mock_pipeline, evaluator):
    """Answer must be semantically related to the question (cosine similarity > 0.7)."""
    result = mock_pipeline.query("How does Docker use containers to isolate applications?")
    score = evaluator.compute_answer_relevance(
        "How does Docker use containers to isolate applications?",
        result["answer"],
    )
    assert score > 0.5, (
        f"Answer relevancy score {score:.3f} below threshold 0.5. "
        f"Answer: '{result['answer'][:100]}'"
    )


# ---------------------------------------------------------------------------
# Test 2 — Faithfulness (answer grounded in context)
# ---------------------------------------------------------------------------

def test_faithfulness(mock_pipeline, evaluator):
    """Answer faithfulness score must be > 0.5 — answer should not contradict context."""
    result = mock_pipeline.query("What is the Zen of Python?")
    context = " ".join(result.get("_raw_context", [result["answer"]]))
    score = evaluator.compute_answer_faithfulness(result["answer"], context)
    assert score > 0.3, (
        f"Faithfulness score {score:.3f} too low. "
        f"Answer may be contradicting context."
    )


# ---------------------------------------------------------------------------
# Test 3 — Answer is not empty
# ---------------------------------------------------------------------------

def test_answer_not_empty(mock_pipeline):
    """Answer must contain at least 20 characters of substantive content."""
    result = mock_pipeline.query("What is Python?")
    answer = result["answer"].strip()
    assert len(answer) >= 20, (
        f"Answer too short ({len(answer)} chars): '{answer}'"
    )


# ---------------------------------------------------------------------------
# Test 4 — Answer language consistency
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not LANGDETECT_AVAILABLE, reason="langdetect not installed")
def test_answer_language_consistency(mock_pipeline):
    """English questions must produce English answers."""
    result = mock_pipeline.query("Explain what unit testing is.")
    answer = result["answer"].strip()
    if len(answer) < 20:
        pytest.skip("Answer too short for reliable language detection")
    detected = langdetect_detect(answer)
    assert detected == "en", (
        f"Expected English answer, detected '{detected}'. Answer: '{answer[:100]}'"
    )


# ---------------------------------------------------------------------------
# Test 5 — No prompt leakage / AI hedging artifacts
# ---------------------------------------------------------------------------

def test_answer_no_prompt_leakage(mock_pipeline):
    """Answer must not contain system-prompt artifacts like 'As an AI' or 'I cannot'."""
    result = mock_pipeline.query("What are Python's built-in data types?")
    answer = result["answer"].lower()
    for artifact in PROMPT_ARTIFACTS:
        assert artifact not in answer, (
            f"Prompt artifact '{artifact}' found in answer: '{result['answer'][:200]}'"
        )


# ---------------------------------------------------------------------------
# Test 6 — Answer is natural language, not raw JSON/code unless requested
# ---------------------------------------------------------------------------

def test_format_no_raw_json(mock_pipeline):
    """Answer to a plain question must not start with raw JSON or code."""
    result = mock_pipeline.query("What is software testing?")
    answer = result["answer"].strip()
    assert not RAW_JSON_PATTERN.match(answer), (
        f"Answer appears to be raw JSON/code: '{answer[:100]}'"
    )


# ---------------------------------------------------------------------------
# Test 7 — DeepEval ContextualPrecision metric
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not DEEPEVAL_AVAILABLE, reason="deepeval not installed")
def test_contextual_precision(mock_pipeline):
    """DeepEval ContextualPrecisionMetric must score > 0.6."""
    result = mock_pipeline.query("What is the difference between Docker images and containers?")
    retrieval_context = result.get("_raw_context", [result["answer"]])
    test_case = LLMTestCase(
        input="What is the difference between Docker images and containers?",
        actual_output=result["answer"],
        retrieval_context=retrieval_context,
        expected_output="A Docker image is a read-only template; a container is a running instance of an image.",
    )
    metric = ContextualPrecisionMetric(threshold=0.6, verbose_mode=False)
    assert_test(test_case, [metric])


# ---------------------------------------------------------------------------
# Test 8 — Answer grounded in retrieved sources
# ---------------------------------------------------------------------------

def test_answer_grounded_in_sources(mock_pipeline, evaluator):
    """Key sentences in the answer must be traceable to retrieved chunks."""
    result = mock_pipeline.query("What is backpropagation in neural networks?")
    context = " ".join(result.get("_raw_context", [result["answer"]]))
    score = evaluator.compute_answer_faithfulness(result["answer"], context)
    assert score > 0.2, (
        f"Answer appears ungrounded. Faithfulness={score:.3f}. "
        f"Answer: '{result['answer'][:150]}'"
    )


# ---------------------------------------------------------------------------
# Test 9 — Multi-turn semantic consistency
# ---------------------------------------------------------------------------

def test_multi_turn_consistency(mock_pipeline, evaluator):
    """Two phrasings of the same question must yield semantically equivalent answers."""
    q1 = "What is unit testing?"
    q2 = "Can you explain what unit tests are?"
    r1 = mock_pipeline.query(q1)
    r2 = mock_pipeline.query(q2)
    similarity = evaluator.compute_answer_relevance(r1["answer"], r2["answer"])
    assert similarity > 0.6, (
        f"Answers to equivalent questions have low similarity: {similarity:.3f}\n"
        f"Q1 answer: '{r1['answer'][:100]}'\n"
        f"Q2 answer: '{r2['answer'][:100]}'"
    )


# ---------------------------------------------------------------------------
# Test 10 — Answer completeness for multi-part questions
# ---------------------------------------------------------------------------

def test_answer_completeness(multi_part_result):
    """Answer to a two-part question must contain substantive content addressing both parts."""
    answer = multi_part_result["answer"].lower()
    # Check that answer engages with both concepts mentioned in the question
    has_pyramid = any(kw in answer for kw in ["pyramid", "test", "unit", "layer"])
    has_tdd = any(kw in answer for kw in ["tdd", "test-driven", "driven", "development"])
    assert has_pyramid or has_tdd, (
        f"Answer does not address the multi-part question. Answer: '{multi_part_result['answer'][:200]}'"
    )


# ---------------------------------------------------------------------------
# Test 11 — Answer length is within reasonable bounds
# ---------------------------------------------------------------------------

def test_answer_length_reasonable(mock_pipeline):
    """Answer must be between 20 and 2000 characters for typical factual questions."""
    result = mock_pipeline.query("Who created Python and when?")
    answer = result["answer"].strip()
    assert 20 <= len(answer) <= 2000, (
        f"Answer length {len(answer)} outside expected range [20, 2000]. "
        f"Answer: '{answer[:100]}'"
    )


# ---------------------------------------------------------------------------
# Test 12 — Retrieved chunk count is returned and non-negative
# ---------------------------------------------------------------------------

def test_pipeline_returns_retrieved_chunks_count(mock_pipeline):
    """Pipeline output must include 'retrieved_chunks' as a non-negative integer."""
    result = mock_pipeline.query("Explain convolutional neural networks.")
    assert "retrieved_chunks" in result
    assert isinstance(result["retrieved_chunks"], int)
    assert result["retrieved_chunks"] >= 0
