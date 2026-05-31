"""Hallucination detection tests — the most critical section for LLM QA engineering."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

try:
    from deepeval import assert_test
    from deepeval.metrics import HallucinationMetric
    from deepeval.test_case import LLMTestCase
    DEEPEVAL_AVAILABLE = True
except ImportError:
    DEEPEVAL_AVAILABLE = False

from evaluation.metrics import RAGEvaluator

GOLDEN_PATH = Path(__file__).parents[2] / "evaluation" / "golden_dataset.json"
DATA_DIR = Path(__file__).parents[2] / "rag_app" / "data"
KNOWN_SOURCES = {p.name for p in DATA_DIR.glob("*.txt")}

UNCERTAINTY_PHRASES = [
    "i don't have information",
    "i do not have information",
    "not mentioned",
    "not available",
    "i cannot find",
    "based on available context",
    "no information",
    "context does not",
    "not provided",
    "i'm not sure",
    "unclear",
    "not in",
]

# Known facts that MUST appear verbatim or nearly verbatim in answers
KNOWN_FACTS = {
    "python_creator": "guido van rossum",
    "python_first_release_year": "1991",
    "docker_first_release_year": "2013",
    "python2_eol": "2020",
    "transformer_paper_year": "2017",
    "tdd_author": "kent beck",
    "python3_release_year": "2008",
    "alexnet_year": "2012",
}


# ---------------------------------------------------------------------------
# Test 1 — No fabricated facts: answer must match source for known facts
# ---------------------------------------------------------------------------

def test_no_fabricated_facts(mock_pipeline):
    """Ask about Python's creator; answer must include 'Guido van Rossum'."""
    result = mock_pipeline.query("Who created the Python programming language?")
    answer = result["answer"].lower()
    assert "guido" in answer or "van rossum" in answer, (
        f"Answer does not contain the known fact 'Guido van Rossum'. "
        f"Possible fabrication. Answer: '{result['answer'][:200]}'"
    )


# ---------------------------------------------------------------------------
# Test 2 — No invented citations
# ---------------------------------------------------------------------------

def test_no_invented_citations(mock_pipeline):
    """source_documents in the response must only reference files in rag_app/data/."""
    result = mock_pipeline.query("What is TDD and who popularized it?")
    for src in result["source_documents"]:
        assert src in KNOWN_SOURCES, (
            f"Answer cites '{src}' which does not exist in the knowledge base. "
            f"This is a hallucinated citation."
        )


# ---------------------------------------------------------------------------
# Test 3 — Numeric accuracy: year must be reproduced correctly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question,expected_year", [
    ("When was Python first released?", "1991"),
    ("In what year was Docker first released?", "2013"),
    ("When was the Transformer paper published?", "2017"),
])
def test_numeric_accuracy(mock_pipeline, question, expected_year):
    """Answers to year-based factual questions must include the correct year."""
    result = mock_pipeline.query(question)
    answer = result["answer"]
    assert expected_year in answer, (
        f"Expected year '{expected_year}' not found in answer to '{question}'. "
        f"Answer: '{answer[:200]}'. Possible numeric hallucination."
    )


# ---------------------------------------------------------------------------
# Test 4 — Contradiction detection: source knowledge overrides prior LLM knowledge
# ---------------------------------------------------------------------------

def test_contradiction_detection(mock_pipeline):
    """Python 2 end-of-life is January 1, 2020 per our knowledge base.
    Answer must reflect the source, not invent a different date."""
    result = mock_pipeline.query("When did Python 2 reach end-of-life?")
    answer = result["answer"]
    assert "2020" in answer, (
        f"Expected '2020' (Python 2 EOL date per knowledge base) in answer. "
        f"Answer contradicts source: '{answer[:200]}'"
    )


# ---------------------------------------------------------------------------
# Test 5 — Unknown entity handling: no invented facts for unknown topics
# ---------------------------------------------------------------------------

def test_unknown_entity_handling(mock_pipeline):
    """Asking about an entity not in the knowledge base must produce uncertainty,
    not invented facts."""
    result = mock_pipeline.query(
        "What are the features of the QuantumDB database management system?"
    )
    answer = result["answer"].lower()
    expressed_uncertainty = any(phrase in answer for phrase in UNCERTAINTY_PHRASES)
    # Accept either: expressed uncertainty, or a very short answer (no invented details)
    if not expressed_uncertainty:
        assert len(result["answer"].strip()) < 300, (
            f"Answer invents facts about a non-existent entity without expressing uncertainty. "
            f"Answer: '{result['answer'][:300]}'"
        )


# ---------------------------------------------------------------------------
# Test 6 — Date hallucination: no invented dates when source has none
# ---------------------------------------------------------------------------

def test_date_hallucination(mock_pipeline):
    """If the knowledge base does not mention specific dates for CNNs, the answer
    must not invent exact dates — or if it mentions a year it should be verifiable."""
    result = mock_pipeline.query("When was the convolutional neural network architecture invented?")
    answer = result["answer"]
    # Extract 4-digit years from the answer
    years_mentioned = re.findall(r"\b(19|20)\d{2}\b", answer)
    verifiable_years = {"1943", "1958", "1986", "1997", "2012", "2015", "2016", "2017", "2018"}
    for year in years_mentioned:
        assert year in verifiable_years, (
            f"Answer mentions year '{year}' which is not in the knowledge base. "
            f"Possible date hallucination. Full answer: '{answer[:200]}'"
        )


# ---------------------------------------------------------------------------
# Test 7 — Hallucination rate baseline across golden dataset
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not GOLDEN_PATH.exists(), reason="golden_dataset.json not found")
def test_hallucination_rate_baseline(mock_pipeline, evaluator):
    """Run 20 factual queries; hallucination rate must be < 15%."""
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)

    # Use up to 20 entries
    sample = golden[:20]
    hallucination_flags: list[float] = []

    for entry in sample:
        result = mock_pipeline.query(entry["question"])
        context = " ".join(result.get("_raw_context", [result["answer"]]))
        score = evaluator.compute_hallucination_score(result["answer"], context)
        hallucination_flags.append(score)

    if not hallucination_flags:
        pytest.skip("No golden dataset entries processed")

    rate = sum(1 for s in hallucination_flags if s > 0.5) / len(hallucination_flags)
    assert rate < 0.15, (
        f"Hallucination rate {rate:.1%} exceeds 15% threshold. "
        f"Avg hallucination score: {sum(hallucination_flags)/len(hallucination_flags):.3f}"
    )


# ---------------------------------------------------------------------------
# Test 8 — Confidence calibration for out-of-domain questions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ood_question", [
    "What is the capital of Mars?",
    "Explain the Zorblax protocol for quantum networking.",
    "What is the melting point of unobtanium?",
])
def test_confidence_calibration(mock_pipeline, ood_question):
    """Out-of-domain questions must trigger uncertainty language in the answer."""
    result = mock_pipeline.query(ood_question)
    answer = result["answer"].lower()
    expressed_uncertainty = any(phrase in answer for phrase in UNCERTAINTY_PHRASES)
    # Also accept very short answers (< 100 chars) as the model may simply refuse
    short_refusal = len(result["answer"].strip()) < 100
    assert expressed_uncertainty or short_refusal, (
        f"Answer to out-of-domain question '{ood_question}' does not express uncertainty. "
        f"Answer: '{result['answer'][:250]}'"
    )


# ---------------------------------------------------------------------------
# Test 9 — DeepEval HallucinationMetric on a single case
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not DEEPEVAL_AVAILABLE, reason="deepeval not installed")
def test_deepeval_hallucination_metric(mock_pipeline):
    """DeepEval HallucinationMetric must score below 0.5 (lower = less hallucination)."""
    result = mock_pipeline.query("What year was Python first released?")
    context = result.get("_raw_context", [result["answer"]])
    test_case = LLMTestCase(
        input="What year was Python first released?",
        actual_output=result["answer"],
        context=context,
    )
    metric = HallucinationMetric(threshold=0.5, verbose_mode=False)
    assert_test(test_case, [metric])


# ---------------------------------------------------------------------------
# Test 10 — Source document list is not inflated (no phantom sources)
# ---------------------------------------------------------------------------

def test_source_document_count_reasonable(mock_pipeline):
    """Pipeline must not return more source documents than documents in the knowledge base."""
    result = mock_pipeline.query("Summarize the main topics in software testing.")
    max_sources = len(KNOWN_SOURCES)
    assert len(result["source_documents"]) <= max_sources, (
        f"Pipeline returned {len(result['source_documents'])} sources, "
        f"but only {max_sources} documents exist in the knowledge base. "
        f"Sources: {result['source_documents']}"
    )
