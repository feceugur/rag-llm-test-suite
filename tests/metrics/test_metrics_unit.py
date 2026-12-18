"""Unit tests for evaluation/metrics.py (RAGEvaluator and helpers)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from evaluation import metrics
from evaluation.metrics import RAGEvaluator

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "evaluation" / "golden_dataset.json"
FAITHFULNESS_THRESHOLD = 0.45  # hard-coded in compute_answer_faithfulness
RELEVANCY_MIN = 0.65  # PASS threshold used by the regression gate

CONTEXT = (
    "Python was created by Guido van Rossum and first released in 1991. "
    "It is a high-level, interpreted programming language."
)
QUESTION = "Who created Python and when was it released?"
CHUNKS = [
    "Python was created by Guido van Rossum and first released in 1991.",
    "Docker packages applications into containers that share the host kernel.",
    "Neural networks learn weights by gradient descent and backpropagation.",
]


@pytest.fixture(scope="module")
def ev() -> RAGEvaluator:
    return RAGEvaluator()


def _fake_embed_with_cosine(cos: float):
    """Return an _embed stand-in: last text is the context [1, 0], others have the given cosine.

    float64 on purpose: the real _embed returns float32, which cannot represent 0.45 exactly.
    """
    sin = math.sqrt(1.0 - cos * cos)

    def fake(texts: list[str]) -> np.ndarray:
        rows = [[cos, sin] for _ in texts[:-1]] + [[1.0, 0.0]]
        return np.array(rows, dtype=np.float64)

    return fake


# Equivalence partitioning: empty-answer class
def test_faithfulness_is_zero_for_empty_answer(ev):
    score = ev.compute_answer_faithfulness("", CONTEXT)
    assert score == 0.0, f"answer='' context={CONTEXT!r}: got {score}, expected 0.0"


# Equivalence partitioning: correct refusal with empty context class
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known issue: a correct refusal with empty context gets faithfulness 0.0 "
    "(counted as full hallucination)",
)
def test_correct_refusal_with_empty_context_is_not_scored_as_hallucination(ev):
    answer = "I don't have information about that in the provided documents."
    halluc = ev.compute_hallucination_score(answer, "")
    assert halluc < 1.0, (
        f"refusal answer={answer!r}, context='': hallucination={halluc}, expected < 1.0"
    )


# Boundary values via test double: cosine just below / at / just above 0.45
@pytest.mark.parametrize(
    ("cosine", "expected"),
    [
        pytest.param(0.449, 0.0, id="just_below_0.449_unsupported"),
        pytest.param(0.45, 1.0, id="at_0.45_supported"),
        pytest.param(0.451, 1.0, id="just_above_0.451_supported"),
    ],
)
def test_faithfulness_threshold_decision_at_boundary(monkeypatch, ev, cosine, expected):
    answer = "A sentence long enough to count."
    monkeypatch.setattr(metrics, "_embed", _fake_embed_with_cosine(cosine))
    score = ev.compute_answer_faithfulness(answer, "some context")
    assert score == expected, (
        f"answer={answer!r} cosine={cosine} threshold={FAITHFULNESS_THRESHOLD}: "
        f"faithfulness={score}, expected {expected}"
    )


# Metamorphic (identity): answer == context gives faithfulness 1.0
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known issue: compute_answer_faithfulness(x, x) returns 0.5 instead of 1.0 "
    "for GD-004, GD-010 and GD-013 (answer identical to context)",
)
def test_faithfulness_is_one_when_answer_equals_context_gd004():
    entries = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    text = next(e["expected_answer"] for e in entries if e["id"] == "GD-004")
    score = RAGEvaluator().compute_answer_faithfulness(text, text)
    assert score == pytest.approx(1.0), (
        f"GD-004 answer == context == {text!r}: faithfulness={score}, expected 1.0"
    )


# Metamorphic: appending an unsupported sentence must lower faithfulness (positive anchor: base == 1.0)
def test_adding_unsupported_sentence_lowers_faithfulness(ev):
    base = "Python was created by Guido van Rossum and first released in 1991."
    extended = base + " Bananas are cultivated mostly in tropical regions of Ecuador."
    before = ev.compute_answer_faithfulness(base, CONTEXT)
    after = ev.compute_answer_faithfulness(extended, CONTEXT)
    assert before == pytest.approx(1.0), (
        f"answer={base!r} context={CONTEXT!r}: faithfulness={before}, expected 1.0"
    )
    assert after < before, (
        f"answer={extended!r} context={CONTEXT!r}: faithfulness after={after}, "
        f"expected strictly < base score {before}"
    )


# Metamorphic: reordering retrieved chunks must not change context relevance
def test_context_relevance_ignores_chunk_order(ev):
    original = ev.compute_context_relevance(QUESTION, CHUNKS)
    reordered = ev.compute_context_relevance(QUESTION, list(reversed(CHUNKS)))
    assert original == pytest.approx(reordered, abs=1e-6), (
        f"q={QUESTION!r}: original order={original}, reversed order={reordered}, expected equal"
    )


# Reference-data oracle: every golden expected answer should pass the relevancy threshold.
# Measured 2026-12-15 (Python 3.11.18, arm64, sentence-transformers/all-MiniLM-L6-v2),
# answers below RELEVANCY_MIN=0.65:
#   GD-002=0.5624, GD-007=0.6414, GD-008=0.6300, GD-009=0.5436, GD-013=0.5373
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known issue: thresholds (0.65 etc.) are not calibrated against the reference answers",
)
def test_golden_reference_answers_pass_relevancy_threshold(ev):
    entries = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    scores = {
        e["id"]: ev.compute_answer_relevance(e["question"], e["expected_answer"]) for e in entries
    }
    failing = {k: round(v, 3) for k, v in scores.items() if v < RELEVANCY_MIN}
    assert not failing, (
        f"reference answers below relevancy threshold {RELEVANCY_MIN}: {failing}, expected none"
    )


UNRELATED_CHUNKS = [
    "Neural Network Hyperparameters\n\nHyperparameters such as the learning rate, batch size, "
    "number of hidden layers and dropout rate are set before training and strongly influence how "
    "well a neural network converges. Tuning them is usually done with grid search, random search "
    "or Bayesian optimization.",
    "Convolutional Neural Networks\n\nA CNN applies small learnable filters across an image to "
    "detect edges, textures and shapes. Pooling layers reduce the spatial size of the feature "
    "maps, and the final fully connected layers produce the class scores.",
    "Mocks and Test Doubles\n\nMocks, stubs, fakes and spies replace real dependencies in a "
    "unit test so that it runs fast and in isolation. A mock records the calls made to it and "
    "lets the test verify the interaction.",
]


# Metamorphic: unrelated chunks joined into the context must not turn supported sentences into unsupported ones
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known issue: faithfulness compares sentences with one mean context vector",
)
def test_faithfulness_is_one_for_sentences_copied_from_one_chunk_among_unrelated_chunks(ev):
    """Sentences copied word for word from one chunk are supported, however many unrelated chunks are joined in."""
    pyramid_chunk = (
        "The Test Pyramid\n\nThe test pyramid, introduced by Mike Cohn, describes the optimal "
        "distribution of tests: many unit tests at the base (fast, cheap), fewer integration "
        "tests in the middle, and even fewer end-to-end tests at the top (slow, expensive)."
    )
    answer = (
        "The test pyramid, introduced by Mike Cohn, describes the optimal distribution of tests. "
        "Many unit tests sit at the base (fast, cheap). "
        "Even fewer end-to-end tests sit at the top (slow, expensive)."
    )
    context = " ".join([pyramid_chunk, *UNRELATED_CHUNKS])
    score = ev.compute_answer_faithfulness(answer, context)
    assert score == pytest.approx(1.0), (
        f"answer={answer!r} context={context!r}: faithfulness={score}, "
        f"expected 1.0 (threshold {FAITHFULNESS_THRESHOLD})"
    )


# Equivalence partitioning: short correct sentence supported by one chunk, diluted by unrelated chunks
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known issue: faithfulness compares sentences with one mean context vector",
)
def test_faithfulness_is_one_for_short_supported_sentence_among_unrelated_chunks(ev):
    """A short correct sentence supported by one chunk counts as supported (faithfulness 1.0)."""
    coverage_chunk = (
        "Code Coverage\n\nCode coverage measures the percentage of source code executed during "
        "testing. A coverage target of 80% is commonly recommended."
    )
    answer = "A commonly recommended coverage target is 80%."
    context = " ".join([coverage_chunk, *UNRELATED_CHUNKS])
    score = ev.compute_answer_faithfulness(answer, context)
    assert score == pytest.approx(1.0), (
        f"answer={answer!r} context={context!r}: faithfulness={score}, "
        f"expected 1.0 (threshold {FAITHFULNESS_THRESHOLD})"
    )


# Determinism: same input scored twice gives the same value (per metric)
def test_metrics_are_deterministic_for_identical_input(ev):
    metric_calls = {
        "context_relevance": lambda: ev.compute_context_relevance(QUESTION, CHUNKS),
        "answer_faithfulness": lambda: ev.compute_answer_faithfulness(CONTEXT, CONTEXT),
        "answer_relevance": lambda: ev.compute_answer_relevance(QUESTION, CONTEXT),
        "context_precision": lambda: ev.compute_context_precision(QUESTION, CHUNKS, CONTEXT),
    }
    for name, call in metric_calls.items():
        first, second = call(), call()
        assert second == pytest.approx(first, abs=1e-6), (
            f"metric={name} q={QUESTION!r}: first run={first}, second run={second}, expected equal (abs=1e-6)"
        )
