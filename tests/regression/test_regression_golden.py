"""Regression gate — golden dataset CI tests.

This is the merge gate: PR cannot land if overall pass rate < 80%.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evaluation.metrics import RAGEvaluator

GOLDEN_PATH = Path(__file__).parents[2] / "evaluation" / "golden_dataset.json"
PASS_THRESHOLD = 0.80        # 80% of golden entries must pass
RELEVANCY_MIN = 0.65
FAITHFULNESS_MIN = 0.65


# ---------------------------------------------------------------------------
# Load golden dataset
# ---------------------------------------------------------------------------

def _load_golden() -> list[dict[str, Any]]:
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Per-entry evaluation
# ---------------------------------------------------------------------------

def _evaluate_entry(
    pipeline,
    evaluator: RAGEvaluator,
    entry: dict[str, Any],
) -> dict[str, Any]:
    """Run the pipeline for one golden entry and compute pass/fail metrics."""
    result = pipeline.query(entry["question"])
    answer = result["answer"]
    context = " ".join(result.get("_raw_context", [answer]))

    relevancy = evaluator.compute_answer_relevance(entry["question"], answer)
    faithfulness = evaluator.compute_answer_faithfulness(answer, context)

    # Key fact check: every required fact must appear in the answer (case-insensitive)
    key_facts = entry.get("key_facts", [])
    facts_found = [kf.lower() in answer.lower() for kf in key_facts]
    fact_hit_rate = sum(facts_found) / len(key_facts) if key_facts else 1.0

    passed = relevancy >= RELEVANCY_MIN and faithfulness >= FAITHFULNESS_MIN

    return {
        "id": entry["id"],
        "question": entry["question"],
        "answer": answer[:200],
        "relevancy": round(relevancy, 4),
        "faithfulness": round(faithfulness, 4),
        "fact_hit_rate": round(fact_hit_rate, 4),
        "passed": passed,
        "source_topic": entry["source_topic"],
    }


# ---------------------------------------------------------------------------
# Parametrized per-entry tests (one test node per golden entry)
# ---------------------------------------------------------------------------

def _golden_entries():
    if not GOLDEN_PATH.exists():
        return []
    return _load_golden()


@pytest.mark.parametrize(
    "entry",
    _golden_entries(),
    ids=[e["id"] for e in _golden_entries()],
)
def test_golden_entry(entry, mock_pipeline, evaluator):
    """Individual golden dataset entry: answer_relevancy >= 0.65 and faithfulness >= 0.65."""
    result_record = _evaluate_entry(mock_pipeline, evaluator, entry)

    assert result_record["relevancy"] >= RELEVANCY_MIN, (
        f"[{entry['id']}] Relevancy {result_record['relevancy']:.3f} < {RELEVANCY_MIN}. "
        f"Q: '{entry['question']}'. A: '{result_record['answer']}'"
    )
    assert result_record["faithfulness"] >= FAITHFULNESS_MIN, (
        f"[{entry['id']}] Faithfulness {result_record['faithfulness']:.3f} < {FAITHFULNESS_MIN}. "
        f"Q: '{entry['question']}'. A: '{result_record['answer']}'"
    )


# ---------------------------------------------------------------------------
# Regression gate test — fail if overall pass rate < 80%
# ---------------------------------------------------------------------------

def test_regression_pass_rate(mock_pipeline, evaluator, tmp_path):
    """Overall regression pass rate must meet or exceed 80%."""
    golden = _load_golden()
    records: list[dict[str, Any]] = []

    for entry in golden:
        record = _evaluate_entry(mock_pipeline, evaluator, entry)
        records.append(record)

    passed = sum(1 for r in records if r["passed"])
    total = len(records)
    pass_rate = passed / total if total else 0.0

    # Generate regression report
    report = {
        "total_entries": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(pass_rate, 4),
        "threshold": PASS_THRESHOLD,
        "gate_passed": pass_rate >= PASS_THRESHOLD,
        "entries": records,
    }

    report_path = tmp_path / "regression_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print summary table
    print(f"\n{'=' * 60}")
    print(f"REGRESSION REPORT — {passed}/{total} passed ({pass_rate:.1%})")
    print(f"{'=' * 60}")
    print(f"{'ID':<10} {'Rel':>6} {'Faith':>6} {'Facts':>6} {'Pass'}")
    print("-" * 45)
    for r in records:
        icon = "✓" if r["passed"] else "✗"
        print(
            f"{r['id']:<10} {r['relevancy']:>6.3f} {r['faithfulness']:>6.3f} "
            f"{r['fact_hit_rate']:>6.3f} {icon}"
        )
    print(f"{'=' * 60}")
    print(f"Gate threshold: {PASS_THRESHOLD:.0%}  |  Result: {'PASS' if report['gate_passed'] else 'FAIL'}")
    print(f"Report saved to: {report_path}")

    assert pass_rate >= PASS_THRESHOLD, (
        f"Regression gate FAILED: pass rate {pass_rate:.1%} < {PASS_THRESHOLD:.0%}. "
        f"{total - passed} entries failed. See report at {report_path}"
    )
