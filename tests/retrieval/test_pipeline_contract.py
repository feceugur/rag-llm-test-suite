"""Pipeline contract tests — run against the mock and, with RAG_INTEGRATION=1, the real pipeline."""

from __future__ import annotations


def test_query_returns_retrieved_contexts(mock_pipeline):
    """query() must return 'contexts': a non-empty list of non-empty strings for an in-domain question."""
    result = mock_pipeline.query("What is Docker?")

    assert "contexts" in result, f"query() result has no 'contexts' key: {sorted(result)}"
    contexts = result["contexts"]
    assert isinstance(contexts, list), f"'contexts' must be a list, got {type(contexts).__name__}"
    assert contexts, "'contexts' is empty for an in-domain question"
    assert all(isinstance(c, str) and c.strip() for c in contexts), (
        f"'contexts' must contain only non-empty strings: {contexts!r}"
    )
