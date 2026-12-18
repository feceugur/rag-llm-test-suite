# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A pytest-based quality test suite for a small RAG system. `rag_app/` is the system under test (FAISS + HuggingFace MiniLM embeddings + LangChain `RetrievalQA` over Ollama `llama3`, built from four `.txt` files in `rag_app/data/`). `evaluation/metrics.py` holds `RAGEvaluator`, embedding-based metrics written from scratch. `tests/` covers retrieval, generation, hallucination, performance and a golden-dataset regression gate.

## Environment

- macOS on Apple silicon. Project venv at `.venv`, created with `/opt/homebrew/bin/python3.11` (arm64).
- An x86_64 Python forces torch 2.2.2 and skews latency numbers.
- Conda base must not be active.
- Run Python as .venv/bin/python (or /tmp/venv-ci/bin/python for CI reproduction); do not rely on an activated venv.

## Commands

Always use `.venv/bin/python -m ...` (or `/tmp/venv-ci/bin/python -m ...` for CI reproduction), never bare `python` or `pytest`: the venv may not be activated, and a Homebrew pytest is also on PATH.

```bash
.venv/bin/python -m pip install -r requirements.txt

# Unit mode (default, no Ollama needed): the mock pipeline from conftest.py
.venv/bin/python -m pytest tests/retrieval/ tests/performance/ tests/metrics/  # what CI's unit job runs
.venv/bin/python -m pytest tests/                                     # all suites also run against the mock

# One test
.venv/bin/python -m pytest tests/retrieval/test_retrieval_accuracy.py::test_retrieval_consistency
.venv/bin/python -m pytest "tests/regression/test_regression_golden.py::test_golden_entry[GD-001]"   # golden tests are named by entry id

# Integration mode: needs `ollama serve`, `ollama pull llama3`, and a built index
.venv/bin/python -m rag_app.vectorstore                     # builds rag_app/faiss_index/
RAG_INTEGRATION=1 .venv/bin/python -m pytest tests/ -m "not slow"     # what CI's integration job runs
RAG_INTEGRATION=1 .venv/bin/python -m pytest tests/regression/        # the regression gate

# Lint (same as CI)
.venv/bin/python -m ruff check . --select=E,W,F,I --ignore=E501
.venv/bin/python -m mypy rag_app/ evaluation/ --ignore-missing-imports --strict-optional
```

`pytest.ini` sets `--strict-markers`, so a new marker must be registered there (allowed: `integration`, `slow`, `hallucination`, `regression`, `performance`). It also sets `timeout = 120`, which needs `pytest-timeout`. The first run downloads `all-MiniLM-L6-v2` from HuggingFace.

## Architecture: one test suite, two modes

The key design is in `conftest.py`. The fixtures `mock_pipeline`, `mock_retriever` and `mock_pipeline_factory` return a deterministic `_MockPipeline` by default. When `RAG_INTEGRATION=1` they return a real `rag_app.pipeline.RAGPipeline` instead, despite the `mock_` names. The same test files therefore serve as fast unit tests and as live LLM tests.

- **The pipeline contract both sides must satisfy:** `query(q)` returns a dict with keys `answer`, `source_documents` (filenames), `latency_ms`, `retrieved_chunks` and `contexts` (list[str], the `page_content` of the retrieved chunks), and raises `ValueError` on an empty or whitespace-only question. `retrieve_only(q, k)` returns LangChain-style docs with `page_content` and `metadata["source"]`. `retrieve_with_scores(q, k)` returns `(doc, score)` tuples. If you change `RAGPipeline`'s output, update `_MockPipeline` too, and the other way round.
- **The mock routes by keyword:** it picks a canned answer and context by matching substrings in the question ("docker", "python"/"gil"/"pip", "neural"/"cnn", "test"/"tdd", and out-of-domain words such as "zorblax" that produce an "I don't have information" answer). A new test question, or a new golden-dataset entry, must hit the right keyword branch or it will fail in unit mode.
- **`contexts` is read without a fallback:** the regression gate, the faithfulness/hallucination tests and `generate_eval_report()` use `result["contexts"]`, so a pipeline that omits it raises `KeyError`. `tests/retrieval/test_pipeline_contract.py` checks the key in both modes. `RAGPipeline` does not write `contexts` to `query_log.jsonl`. `RAGEvaluator.compute_answer_faithfulness(answer, contexts)` and `compute_hallucination_score(answer, contexts)` take that list: each answer sentence is compared with its best single chunk (supported at cosine >= 0.45), and a plain `str` raises `TypeError`.
- **Other fixtures:** `real_pipeline` is integration-only and skips when the FAISS index or `langchain_community` is missing. `evaluator` is a session-scoped `RAGEvaluator`, and the embedding model is a lazy module-level singleton in `metrics.py`.
- **Optional dependencies:** DeepEval, langdetect and psutil tests are skipped via `skipif` only when the package is not importable. `skipif` does not check credentials: with deepeval installed but no `OPENAI_API_KEY`, the 2 DeepEval tests run and fail (see Known issues), they are not skipped.

## Thresholds and data

- Pass thresholds are hard-coded constants at the top of each test module. For example, `tests/regression/test_regression_golden.py` has `PASS_THRESHOLD=0.80`, `RELEVANCY_MIN=0.65` and `FAITHFULNESS_MIN=0.65`.
- Pipeline settings are also hard-coded: `OLLAMA_MODEL`/`TOP_K` in `pipeline.py`, and `CHUNK_SIZE=500`/`CHUNK_OVERLAP=50`/the embedding model in `vectorstore.py`. Of the variables in `.env.example`, only `RAG_INTEGRATION` is actually read by the code (in `conftest.py`).
- `evaluation/golden_dataset.json` entries have the fields `id` (`GD-NNN`), `question`, `expected_answer`, `source_topic`, `source_file` and `key_facts`. The hallucination baseline test reuses this file.
- `RAGPipeline.query` appends every call to `rag_app/query_log.jsonl`.

## CI

`.github/workflows/ci.yml` runs these jobs in a chain: lint → unit-tests (mock) → integration-tests (Ollama service container, `-m "not slow"`) → regression-gate (posts a PR comment) → Allure report. The FAISS index cache is keyed on a hash of `rag_app/data/**`, so editing the knowledge base triggers a rebuild.

CI runs on push to main, feat/** and fix/**, and on PRs to main; the v2 branch gets CI only through a PR to main.

## Baseline (2026-12-15, mock mode)

- Command: `python -m pytest tests/`. Environment: Python 3.11.18 arm64 (`.venv`), `sentry-sdk<3`.
- 64 collected, 47 passed, 17 failed in ~65 s.
- Golden gate: 13.3% (2/15).
- Integration baseline (2026-12-17): `RAG_INTEGRATION=1 .venv/bin/python -m pytest tests/ -m "not slow"`. Environment: Apple M2, Python 3.11.18 arm64 (`.venv`), Ollama `llama3:latest` (8B Q4_0, `365c0bd3c000`), no `OPENAI_API_KEY`. 74 collected, 66 passed, 5 failed, 3 xfailed in 428 s. Failures: 2 DeepEval (missing OpenAI credentials), golden GD-004 and GD-015 (faithfulness 0.500), GD-009 (relevancy 0.599).
- Current (2026-12-18, after the max-chunk faithfulness change): `.venv/bin/python -m pytest tests/` → 77 collected, 57 passed, 17 failed, 3 xfailed. Versus the run before the change, only the 2 mean-vector tests changed (XFAIL → PASSED); the same 17 tests fail with the same messages.
- Current (2026-12-18, after adding tests/metrics/test_faithfulness_seeded.py): `.venv/bin/python -m pytest tests/`. Environment: Python 3.11.18 arm64 (`.venv`), mock mode. 98 collected, 66 passed, 17 failed, 15 xfailed in 3.6 s. The 17 failures are the same tests as before.
- Golden gate, integration (2026-12-18): `RAG_INTEGRATION=1 .venv/bin/python -m pytest tests/regression/ -rP`, same environment as the integration baseline. Before the `contexts` change (commit 33bd5e4): 12/15 (80.0%), gate PASS. After: 10/15 (66.7%), gate FAIL. Answers and relevancy unchanged. Faithfulness against the real chunks: GD-008 1.000→0.250, GD-012 1.000→0.500, GD-015 0.500→0.000; GD-004 and GD-009 stay 0.500.
- Golden gate, integration, after max-chunk faithfulness (2026-12-18): same command and environment. 12/15 (80.0%), gate PASS, 3 failed, 13 passed in 129 s. Faithfulness vs. the previous run: GD-008 0.250→0.750 (pass), GD-012 0.500→1.000 (pass), GD-015 stays 0.000. Still failing: GD-004 (faithfulness 0.500), GD-009 (relevancy 0.599) and GD-015. Reports: `reports/integration_after_contexts.txt` and `reports/integration_after_maxchunk.txt` (untracked).

## Known issues (v2 backlog — remove a line when fixed)

- CI on GitHub: lint and unit tests passed in run 50084971306 (PR #1). Integration and the regression gate have never run on GitHub.
- CI integration job never gets past "Initialize containers": the `ollama` service container stays `unhealthy` (run 50084971306, PR #1). The `--health-cmd "curl -sf …/api/tags"` runs inside `ollama/ollama`, which probably has no curl (unverified; the log shows only "unhealthy"). The same block is in the regression-gate job. Integration tests and the regression gate have never run on GitHub.
- The "Generate Allure HTML Report" job reports green with incomplete data: `if: always()` plus `continue-on-error: true` on the artifact downloads hide the missing `regression-report` artifact (run 50084971306). A green report job does not mean the regression gate ran.
- `test_date_hallucination`: the capture group in the year regex makes `re.findall` return "19".
- DeepEval metrics default to an OpenAI judge, so 2 tests fail without `OPENAI_API_KEY`.
- Per-entry golden tests make the 80% gate effectively 100%, and `key_facts` is not used for pass/fail.
- A correct refusal ("I don't have information") with empty context gets faithfulness 0.0, so it counts as a full hallucination.
- Thresholds 0.65, 0.45 and 0.4 are not calibrated against the reference answers.
- `generate_eval_report()` and `compute_context_precision()` are never called (dead code), but the README lists them as features.
- `compute_answer_faithfulness(x, [x])` returns 0.5 instead of 1.0 for GD-004, GD-010 and GD-013 (answer identical to context). Cause: the whole multi-sentence text is the only chunk, and its short second sentence ("It was first released in March 2013.") has cosine 0.05–0.29 with it. The max-chunk change does not affect this case.
- Faithfulness (embedding similarity) only detects off-topic sentences: in tests/metrics/test_faithfulness_seeded.py it misses 12/12 wrong-entity, wrong-number and unsupported-but-true sentences; wrong answers can score higher than correct ones, so no threshold separates them.
- Answer sentence splitting breaks on list numbering: a markdown list ("1. … 2. …") is cut so that "2." ends the previous sentence, which lowers faithfulness (GD-008 scores 0.750 instead of 1.000).
- GD-015: llama3 answers "I don't know" although the ReLU definition is in the retrieved chunk 1; faithfulness 0.000 reflects the real answer failure, and the refusal sentence also has cosine ~0.02 with every chunk.

## Rules

- Numbers in README/docs come only from real test runs, quoted with command and environment.
- Never push, open PRs or change repo visibility without explicit approval.
- Code, comments and commit messages in English.
- Keep `_MockPipeline` and `RAGPipeline` contracts in sync.
- One change at a time, then re-run the relevant tests.
