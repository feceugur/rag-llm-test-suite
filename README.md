# RAG & LLM Test Suite — AI Quality Engineering

[![CI](https://github.com/feceugur/rag-llm-test-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/feceugur/rag-llm-test-suite/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![DeepEval](https://img.shields.io/badge/evaluation-DeepEval-purple.svg)](https://docs.confident-ai.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20%2F%20llama3-orange.svg)](https://ollama.com/)

## v2 (work in progress)

v2 is developed on the `v2` branch (draft PR #1). Numbers below come from real runs recorded in [CLAUDE.md](CLAUDE.md) (Baseline section) or from committed tests.

- **CI:** v1's CI never passed: its only run on `main` stopped at the lint job (GitHub Actions run 26719799842). On v2, the lint and unit-test jobs pass on GitHub (run 50084971306, PR #1). The integration job is still blocked because the Ollama service container never becomes healthy (see Known issues in CLAUDE.md).
- **Faithfulness in integration mode:** the real pipeline returned no context, so faithfulness compared each answer with itself. Fixed: `RAGPipeline.query()` now returns the retrieved chunk texts as `contexts`, and the metrics read them with no fallback.
- **Golden gate with real llama3** (Apple M2, Ollama llama3 8B Q4_0, `RAG_INTEGRATION=1 .venv/bin/python -m pytest tests/regression/ -rP`; source: CLAUDE.md Baseline, 2026-12-18): 80% (answer compared with itself) → 66.7% (real retrieved context, one embedding of the joined chunks) → 80% (each sentence compared with its best single chunk).
- **Seeded hallucination tests:** the embedding faithfulness metric misses 12 of 12 wrong-entity, wrong-number and unsupported-but-true sentences ([tests/metrics/test_faithfulness_seeded.py](tests/metrics/test_faithfulness_seeded.py), marked as strict xfail). It only detects off-topic sentences. An NLI-based metric is the next step.
- **Built with Claude Code:** project instructions in [CLAUDE.md](CLAUDE.md) and two subagents in [.claude/agents/](.claude/agents/) (`test-designer`, `reviewer`).

The sections below describe v1.

---

## Abstract

Testing LLM-powered systems requires an entirely different mindset from testing deterministic software. A traditional unit test verifies that `add(2, 3)` returns `5` — always, identically, forever. A RAG pipeline has no single correct output: the same question asked twice may produce semantically equivalent but textually different answers, retrieved context varies with embedding drift, and the LLM can hallucinate facts that are plausible but wrong. Correctness is now a *probability*, not a boolean. This project builds a production-grade test framework for exactly this challenge: it validates **retrieval accuracy** (did we fetch the right context?), **answer faithfulness** (does the answer respect the source?), **hallucination rate** (is the model inventing facts?), and **latency SLOs** (does it meet performance contracts?) — all using open-source, locally-run models with no API keys required.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         RAG Pipeline (System Under Test)                │
│                                                                         │
│  rag_app/data/         vectorstore.py          pipeline.py              │
│  ┌─────────────┐      ┌─────────────────┐     ┌──────────────────────┐ │
│  │ python_     │      │                 │     │                      │ │
│  │ programming │─────▶│  HuggingFace    │────▶│  FAISS Retriever     │ │
│  │ .txt        │      │  Embeddings     │     │  (top-k similarity)  │ │
│  │ docker.txt  │      │  (MiniLM-L6-v2) │     │                      │ │
│  │ software_   │      │                 │     └──────────┬───────────┘ │
│  │ testing.txt │      └────────┬────────┘                │             │
│  │ neural_     │               │                         ▼             │
│  │ networks.txt│         FAISS Index               ┌──────────┐        │
│  └─────────────┘         (persisted)               │  Ollama  │        │
│                                                    │  llama3  │        │
│                                                    └────┬─────┘        │
│                                                         │              │
│                                                         ▼              │
│                                                    { answer,           │
│                                                      sources,          │
│                                                      latency_ms,       │
│                                                      chunks }          │
└────────────────────────────────────┬────────────────────────────────── ┘
                                     │
         ┌───────────────────────────┼────────────────────────────┐
         │                           │                            │
         ▼                           ▼                            ▼
┌─────────────────┐       ┌──────────────────┐         ┌─────────────────┐
│ tests/retrieval │       │ tests/generation │         │tests/hallucin-  │
│                 │       │                  │         │ation            │
│ • chunk topics  │       │ • relevancy      │         │                 │
│ • score thresh  │       │ • faithfulness   │         │ • fact accuracy │
│ • cross-topic   │       │ • no leakage     │         │ • no citations  │
│ • consistency   │       │ • completeness   │         │ • uncertainty   │
│ • latency < 2s  │       │ • DeepEval       │         │ • baseline rate │
└─────────────────┘       └──────────────────┘         └─────────────────┘
         │                           │                            │
         └───────────────────────────┼────────────────────────────┘
                                     │
         ┌───────────────────────────┼────────────────────────────┐
         │                           │                            │
         ▼                           ▼                            ▼
┌─────────────────┐       ┌──────────────────┐         ┌─────────────────┐
│tests/performance│       │tests/regression  │         │evaluation/      │
│                 │       │                  │         │metrics.py       │
│ • P50 < 5s      │       │ golden_dataset   │         │                 │
│ • P95 < 12s     │       │ .json (15 entries│         │ RAGEvaluator    │
│ • concurrency   │       │ pass rate ≥ 80%) │         │ • faithfulness  │
│ • memory < 2GB  │       │ CI merge gate    │         │ • hallucination │
│ • cold start    │       │                  │         │ • relevance     │
└─────────────────┘       └──────────────────┘         └─────────────────┘
```

---

## Project Structure

```
rag-llm-test-suite/
├── rag_app/
│   ├── data/                    # Knowledge base (4 Wikipedia-sourced .txt files)
│   │   ├── python_programming.txt
│   │   ├── docker.txt
│   │   ├── software_testing.txt
│   │   └── neural_networks.txt
│   ├── vectorstore.py           # FAISS index builder (HuggingFace embeddings)
│   └── pipeline.py              # RetrievalQA chain (Ollama llama3)
│
├── tests/
│   ├── retrieval/               # 12 context accuracy tests
│   │   └── test_retrieval_accuracy.py
│   ├── generation/              # 12 LLM output quality tests (DeepEval)
│   │   └── test_generation_quality.py
│   ├── hallucination/           # 10 hallucination detection tests
│   │   └── test_hallucination.py
│   ├── performance/             # 8 latency / throughput / memory tests
│   │   └── test_performance.py
│   └── regression/              # Golden dataset CI gate (≥ 80% pass rate)
│       └── test_regression_golden.py
│
├── evaluation/
│   ├── metrics.py               # RAGEvaluator — all metrics implemented from scratch
│   └── golden_dataset.json      # 15 question/answer/fact tuples for regression
│
├── conftest.py                  # Shared fixtures (mock + real pipeline, evaluator)
├── pytest.ini                   # Test configuration
├── requirements.txt
├── Dockerfile
├── docker-entrypoint.sh
├── .env.example
├── .github/
│   └── workflows/
│       └── ci.yml               # 5-job CI pipeline with regression gate
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) installed and running
- 8 GB RAM minimum (for llama3 + embeddings)

### Local Setup (unit tests — no Ollama needed)

```bash
git clone https://github.com/fuldeneceugur/rag-llm-test-suite.git
cd rag-llm-test-suite

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run fast unit tests with mock pipeline (no Ollama required)
pytest tests/retrieval/ tests/performance/ -v
```

### Local Setup (full integration tests with Ollama)

```bash
# 1. Start Ollama and pull the model
ollama serve &
ollama pull llama3

# 2. Build the FAISS vectorstore from the knowledge base
python -m rag_app.vectorstore

# 3. Run all tests
RAG_INTEGRATION=1 pytest tests/ -v

# 4. Run just the regression gate
RAG_INTEGRATION=1 pytest tests/regression/ -v --tb=short
```

### Docker

```bash
# Build and run the full suite inside Docker
docker build -t rag-llm-test-suite .
docker run --rm rag-llm-test-suite

# Run only unit tests (no Ollama in container)
docker run --rm -e RAG_INTEGRATION=0 rag-llm-test-suite \
  pytest tests/retrieval/ tests/performance/ -v
```

---

## Test Categories

| Category | File | What It Tests | Key Metric | Pass Threshold |
|---|---|---|---|---|
| **Retrieval Accuracy** | `tests/retrieval/` | FAISS retrieves relevant chunks for each query | Cosine similarity ≥ 0.6 | All 12 tests pass |
| **Generation Quality** | `tests/generation/` | LLM answers are relevant, faithful, well-formatted | Answer relevancy > 0.7 | All 12 tests pass |
| **Hallucination Detection** | `tests/hallucination/` | Model does not fabricate facts, dates, or citations | Hallucination rate < 15% | All 10 tests pass |
| **Performance** | `tests/performance/` | Latency SLOs: P50 < 5s, P95 < 12s, memory < 2 GB | P95 latency, RSS memory | All 8 tests pass |
| **Regression Gate** | `tests/regression/` | 15 golden Q&A pairs: relevancy ≥ 0.65 + faithfulness ≥ 0.65 | Pass rate ≥ 80% | **CI merge gate** |

---

## Key QA Concepts Demonstrated

### Retrieval Accuracy Validation
The retriever is tested in isolation from the LLM. Cross-topic isolation tests (Python query → no Docker chunks), score threshold tests, and consistency tests verify that the vector search layer is semantically correct before the LLM ever sees the context.

### Hallucination Rate Measurement
The `RAGEvaluator.compute_hallucination_score()` method measures what fraction of answer sentences cannot be traced back to the retrieved context. The golden dataset baseline test asserts that across 15 representative queries, the hallucination rate stays below 15% — providing a measurable quality contract.

### Faithfulness Scoring
Answer faithfulness (fraction of answer sentences semantically supported by the context, cosine similarity ≥ 0.45) is computed for every golden dataset entry. This directly distinguishes answers grounded in the knowledge base from answers that rely on the LLM's parametric memory.

### Non-Deterministic Output Testing Strategies
Because LLM outputs are non-deterministic, tests avoid brittle exact-match assertions. Instead, they use: semantic similarity thresholds (cosine similarity > 0.7), keyword presence checks for known facts, fraction-based metrics (faithfulness, hallucination rate), DeepEval's LLM-as-judge metrics, and pass-rate gates across batches rather than individual assertions.

### Golden Dataset Regression
The `evaluation/golden_dataset.json` file encodes 15 expert-curated question/expected-answer/key-facts triples that represent the system's core quality contract. Every PR runs the full regression gate before merging, providing a continuous quality baseline over time.

### LLM Performance Benchmarking
The performance suite measures end-to-end latency (P50/P95 across 10 queries), retrieval-only latency (FAISS search without LLM), concurrent query handling (3 threads), and process memory under sustained load — the same metrics used in production LLM system monitoring.

---

## Evaluation Metrics (evaluation/metrics.py)

| Method | Description | Range |
|---|---|---|
| `compute_context_relevance` | Mean cosine sim between query and retrieved chunks | 0–1, ↑ better |
| `compute_answer_faithfulness` | Fraction of answer sentences supported by context | 0–1, ↑ better |
| `compute_hallucination_score` | Complement of faithfulness (1 − faithfulness) | 0–1, ↓ better |
| `compute_answer_relevance` | Cosine sim between question and answer | 0–1, ↑ better |
| `compute_context_precision` | Fraction of retrieved chunks relevant to answer | 0–1, ↑ better |
| `generate_eval_report` | Batch aggregation: pass rate, avg scores, P95 latency | Summary dict |

---

## CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs 5 jobs on every push and PR:

```
Push / PR
    │
    ▼
[1] lint ──────────────── ruff + mypy
    │
    ▼
[2] unit-tests ─────────── retrieval/ + performance/ (mock, no Ollama)
    │
    ▼
[3] integration-tests ──── full suite with Ollama Docker service
    │
    ▼
[4] regression-gate ─────── golden dataset ≥ 80% → posts PR comment
    │
    ▼
[5] report ─────────────── Allure HTML artifact (30-day retention)
```

Caches: pip packages, HuggingFace model weights, FAISS index (keyed on `rag_app/data/` hash).

---

## Contributing

1. Fork and clone the repo
2. `pip install -r requirements.txt`
3. Run unit tests: `pytest tests/retrieval/ tests/performance/ -v`
4. Open a PR — the regression gate will post results automatically

---

## License

MIT — see [LICENSE](LICENSE).
