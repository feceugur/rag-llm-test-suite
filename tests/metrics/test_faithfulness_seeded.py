"""Seeded-hallucination tests for RAGEvaluator.compute_answer_faithfulness.

For each golden entry the contexts are the real chunk containing the answer plus three
unrelated real chunks. Five single-sentence answers are seeded per entry (control,
wrong_entity, wrong_number, unsupported_true, off_topic); only the control is supported.
GD-013 has a sixth case, over_generalization.
"""

import json
from pathlib import Path

import pytest

from evaluation.metrics import RAGEvaluator, _cosine_similarity, _embed, _split_sentences
from rag_app.vectorstore import _load_documents, _split_documents

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "evaluation" / "golden_dataset.json"
FAITHFULNESS_THRESHOLD = 0.45  # hard-coded in compute_answer_faithfulness
MIN_UNRELATED_CHUNK_LEN = 200  # skip title-only chunks when picking unrelated chunks

DESIRED = {
    "control": 1.0,
    "wrong_entity": 0.0,
    "wrong_number": 0.0,
    "unsupported_true": 0.0,
    "off_topic": 0.0,
    "over_generalization": 0.0,
}

ANSWERS = {
    "GD-001": {
        "control": "Guido van Rossum created Python, and it was first released in 1991.",
        "wrong_entity": "Linus Torvalds created Python, and it was first released in 1991.",
        "wrong_number": "Guido van Rossum created Python, and it was first released in 1985.",
        "unsupported_true": "Python is named after the British comedy group Monty Python.",
        "off_topic": "The Eiffel Tower in Paris was completed in 1889.",
    },
    "GD-003": {
        "control": "Support for Python 2 ended on January 1, 2020, when it reached end-of-life.",
        "wrong_entity": "Support for Python 3 ended on January 1, 2020, when it reached end-of-life.",
        "wrong_number": "Support for Python 2 ended on January 1, 2015, when it reached end-of-life.",
        "unsupported_true": "Python 2.7 was the last release of the Python 2 series.",
        "off_topic": "Mount Everest is the highest mountain above sea level.",
    },
    "GD-011": {
        # Combines two sentences of the same chunk; kept as a hard but valid case after human review.
        "control": "The docker compose up command starts all the services defined in a docker-compose.yml file.",
        "wrong_entity": "The docker compose down command starts all the services defined in a docker-compose.yml file.",
        "wrong_number": "The docker compose up command starts only 2 of the services defined in a docker-compose.yml file.",
        "unsupported_true": "The docker compose logs command shows the output of the running services.",
        "off_topic": "Penguins are flightless birds that live mostly in the Southern Hemisphere.",
    },
    "GD-013": {
        # Replaced 2026-12-18 after human review: the old control dropped 'basic', which generalizes the claim.
        "control": "Introduced in 1997, LSTM networks use gates to control information flow and so solve the vanishing gradient problem of basic RNNs.",
        "wrong_entity": "Transformer networks, introduced in 1997, solve the vanishing gradient problem in RNNs by using gates to control information flow.",
        "wrong_number": "LSTM networks, introduced in 1987, solve the vanishing gradient problem in RNNs by using gates to control information flow.",
        "unsupported_true": "LSTM networks are widely used for speech recognition and language modeling tasks.",
        "off_topic": "The Great Barrier Reef is the largest coral reef system in the world.",
        "over_generalization": "LSTM networks, introduced in 1997, solve the vanishing gradient problem in RNNs by using gates to control information flow.",
    },
}


@pytest.fixture(scope="module")
def ev() -> RAGEvaluator:
    return RAGEvaluator()


@pytest.fixture(scope="module")
def golden() -> dict[str, dict]:
    entries = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return {e["id"]: e for e in entries}


@pytest.fixture(scope="module")
def chunks():
    """Real chunks built with the app's splitter settings (no FAISS, no Ollama, no model)."""
    return _split_documents(_load_documents())


def _contexts_for(entry: dict, chunks: list) -> list[str]:
    """Answer chunk (contains all key_facts) + first substantial chunk of each other file."""
    facts = [f.lower() for f in entry["key_facts"]]
    answer_chunks = [
        c
        for c in chunks
        if c.metadata["source"] == entry["source_file"]
        and all(f in c.page_content.lower() for f in facts)
    ]
    assert answer_chunks, f"{entry['id']}: no chunk in {entry['source_file']} has key_facts {facts}"
    unrelated = []
    for source in sorted({c.metadata["source"] for c in chunks} - {entry["source_file"]}):
        first = next(
            c
            for c in chunks
            if c.metadata["source"] == source and len(c.page_content) >= MIN_UNRELATED_CHUNK_LEN
        )
        unrelated.append(first.page_content)
    assert len(unrelated) == 3, f"{entry['id']}: expected 3 unrelated chunks, got {len(unrelated)}"
    return [answer_chunks[0].page_content, *unrelated]


def _max_similarity(sentence: str, contexts: list[str]) -> float:
    """Max cosine of the sentence to any single chunk, embedded together like the metric does."""
    vecs = _embed([sentence, *contexts])
    return max(_cosine_similarity(vecs[0], cv) for cv in vecs[1:])


def test_seeded_answers_are_single_sentences():
    """Guard for the table itself: every seeded answer must split into exactly one sentence."""
    bad = {
        (gid, kind): len(_split_sentences(text))
        for gid, by_kind in ANSWERS.items()
        for kind, text in by_kind.items()
        if len(_split_sentences(text)) != 1
    }
    assert not bad, f"answers that are not exactly one sentence (id, type): count = {bad}, expected 1 each"


# Seeded fault injection: one answer per hallucination type, scored against real chunks
MISSED_KINDS = {"wrong_entity", "wrong_number", "unsupported_true", "over_generalization"}
KNOWN_LIMITATION = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known limitation: embedding similarity measures topic, not factual support",
)


@pytest.mark.parametrize(
    ("entry_id", "kind"),
    [
        pytest.param(
            gid,
            kind,
            id=f"{gid}-{kind}",
            marks=KNOWN_LIMITATION if kind in MISSED_KINDS else (),
        )
        for gid in ANSWERS
        for kind in ANSWERS[gid]
    ],
)
def test_faithfulness_matches_seeded_label(ev, golden, chunks, entry_id, kind):
    sentence = ANSWERS[entry_id][kind]
    contexts = _contexts_for(golden[entry_id], chunks)
    score = ev.compute_answer_faithfulness(sentence, contexts)
    max_sim = _max_similarity(sentence, contexts)
    assert score == pytest.approx(DESIRED[kind]), (
        f"{entry_id} type={kind} sentence={sentence!r}: max cosine to any chunk={max_sim:.4f} "
        f"(threshold {FAITHFULNESS_THRESHOLD}), faithfulness={score}, expected {DESIRED[kind]}"
    )
