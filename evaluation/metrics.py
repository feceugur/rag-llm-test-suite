"""RAG evaluation metrics — all implemented from scratch with full type hints."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def _embed(texts: list[str]) -> np.ndarray:
    """Embed a list of texts, returning normalized vectors."""
    model = _get_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(vecs, dtype=np.float32)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D unit-normalized vectors."""
    return float(np.dot(a, b))


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using simple punctuation-based rules."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 5]


class RAGEvaluator:
    """Evaluation helper for RAG pipeline quality metrics.

    All similarity scores are in [0, 1] unless noted otherwise.
    Scores closer to 1.0 indicate better quality.
    """

    def __init__(self) -> None:
        self._model = _get_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_context_relevance(self, query: str, chunks: list[str]) -> float:
        """Compute the average cosine similarity between the query and retrieved chunks.

        Args:
            query: The user question.
            chunks: List of retrieved chunk texts.

        Returns:
            Mean cosine similarity in [0, 1]. Higher = more relevant context.
        """
        if not chunks:
            return 0.0
        texts = [query] + chunks
        embeddings = _embed(texts)
        query_vec = embeddings[0]
        chunk_vecs = embeddings[1:]
        scores = [_cosine_similarity(query_vec, cv) for cv in chunk_vecs]
        return float(np.mean(scores))

    def compute_answer_faithfulness(self, answer: str, contexts: list[str]) -> float:
        """Estimate what fraction of answer sentences are supported by a retrieved chunk.

        For each answer sentence, we compute its cosine similarity to every single
        chunk and keep the highest one. A sentence whose best chunk reaches 0.45 is
        considered 'supported'.

        Args:
            answer: The generated answer text.
            contexts: The retrieved chunk texts (e.g. ``result["contexts"]``).

        Returns:
            Fraction in [0, 1]. Higher = more faithful to source.

        Raises:
            TypeError: if ``contexts`` is a plain string instead of a list of chunks.
        """
        if isinstance(contexts, str):
            raise TypeError("contexts must be a list of chunk strings, not a str")
        sentences = _split_sentences(answer)
        chunks = [c for c in contexts if c.strip()]
        if not sentences or not chunks:
            return 0.0

        embeddings = _embed(sentences + chunks)
        sentence_vecs = embeddings[: len(sentences)]
        chunk_vecs = embeddings[len(sentences) :]

        supported = sum(
            1
            for sv in sentence_vecs
            if max(_cosine_similarity(sv, cv) for cv in chunk_vecs) >= 0.45
        )
        return supported / len(sentences)

    def compute_hallucination_score(self, answer: str, contexts: list[str]) -> float:
        """Estimate the degree to which the answer is NOT grounded in context.

        This is the complement of faithfulness: 0.0 = fully grounded, 1.0 = fully hallucinated.

        Args:
            answer: The generated answer text.
            contexts: The retrieved chunk texts.

        Returns:
            Score in [0, 1]. Lower = less hallucination (better).
        """
        return 1.0 - self.compute_answer_faithfulness(answer, contexts)

    def compute_answer_relevance(self, question: str, answer: str) -> float:
        """Compute semantic similarity between the question and the answer.

        A high score indicates the answer is on-topic and addresses the question.

        Args:
            question: The original user question.
            answer: The generated answer text.

        Returns:
            Cosine similarity in [0, 1]. Higher = more relevant answer.
        """
        if not question.strip() or not answer.strip():
            return 0.0
        embeddings = _embed([question, answer])
        return _cosine_similarity(embeddings[0], embeddings[1])

    def compute_context_precision(
        self, query: str, chunks: list[str], answer: str
    ) -> float:
        """Estimate what proportion of retrieved chunks are relevant to producing the answer.

        A chunk is considered relevant if its similarity to both the query and the answer
        exceeds 0.4. This approximates the ContextualPrecision metric.

        Args:
            query: The user question.
            chunks: Retrieved context chunks.
            answer: The generated answer.

        Returns:
            Precision score in [0, 1].
        """
        if not chunks:
            return 0.0
        texts = [query, answer] + chunks
        embeddings = _embed(texts)
        query_vec, answer_vec = embeddings[0], embeddings[1]
        chunk_vecs = embeddings[2:]

        relevant = sum(
            1
            for cv in chunk_vecs
            if _cosine_similarity(query_vec, cv) >= 0.4
            and _cosine_similarity(answer_vec, cv) >= 0.4
        )
        return relevant / len(chunks)

    def generate_eval_report(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate evaluation metrics across a batch of pipeline result dicts.

        Each result dict must have keys: 'question', 'answer', 'contexts'
        (list[str]) and optionally 'latency_ms' (float).

        Returns a summary dict with:
            pass_rate: fraction with relevance > 0.65 and faithfulness > 0.65
            avg_faithfulness: mean faithfulness score
            avg_hallucination: mean hallucination score
            avg_relevance: mean answer relevance score
            p95_latency_ms: 95th-percentile latency in milliseconds
            total: number of entries evaluated
        """
        if not results:
            return {
                "pass_rate": 0.0,
                "avg_faithfulness": 0.0,
                "avg_hallucination": 0.0,
                "avg_relevance": 0.0,
                "p95_latency_ms": 0.0,
                "total": 0,
            }

        faithfulness_scores: list[float] = []
        relevance_scores: list[float] = []
        latencies: list[float] = []
        passed = 0

        for r in results:
            question = r.get("question", "")
            answer = r.get("answer", "")
            faith = self.compute_answer_faithfulness(answer, r["contexts"])
            rel = self.compute_answer_relevance(question, answer)

            faithfulness_scores.append(faith)
            relevance_scores.append(rel)

            if "latency_ms" in r:
                latencies.append(float(r["latency_ms"]))
            if rel >= 0.65 and faith >= 0.65:
                passed += 1

        def _p95(data: list[float]) -> float:
            if not data:
                return 0.0
            sorted_data = sorted(data)
            k = (len(sorted_data) - 1) * 0.95
            lo, hi = int(k), min(int(k) + 1, len(sorted_data) - 1)
            return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)

        return {
            "pass_rate": round(passed / len(results), 4),
            "avg_faithfulness": round(float(np.mean(faithfulness_scores)), 4),
            "avg_hallucination": round(1.0 - float(np.mean(faithfulness_scores)), 4),
            "avg_relevance": round(float(np.mean(relevance_scores)), 4),
            "p95_latency_ms": round(_p95(latencies), 2),
            "total": len(results),
        }
