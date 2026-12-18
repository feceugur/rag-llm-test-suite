"""RAG pipeline — wraps a LangChain RetrievalQA chain backed by Ollama + FAISS."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from langchain_classic.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS

from rag_app.vectorstore import load_vectorstore

LOG_PATH = Path(__file__).parent / "query_log.jsonl"
OLLAMA_MODEL = "llama3"
TOP_K = 4


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        vectorstore: FAISS | None = None,
        model: str = OLLAMA_MODEL,
        top_k: int = TOP_K,
        log_path: Path = LOG_PATH,
    ) -> None:
        self._vs = vectorstore or load_vectorstore()
        self._model = model
        self._top_k = top_k
        self._log_path = log_path
        self._chain = self._build_chain()

    def _build_chain(self) -> RetrievalQA:
        llm = Ollama(model=self._model, temperature=0.0)
        retriever = self._vs.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self._top_k},
        )
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
        )

    def query(self, question: str) -> dict[str, Any]:
        """Run the RAG pipeline for a question.

        Returns:
            answer: generated answer string
            source_documents: list of source filenames used
            latency_ms: wall-clock time for the full pipeline in milliseconds
            retrieved_chunks: number of chunks returned by the retriever
            contexts: page_content of each retrieved chunk, in retriever order
        """
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")

        t0 = time.perf_counter()
        result = self._chain.invoke({"query": question})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        source_docs = result.get("source_documents", [])
        sources = list(
            dict.fromkeys(
                doc.metadata.get("source", "unknown") for doc in source_docs
            )
        )

        output: dict[str, Any] = {
            "answer": result.get("result", ""),
            "source_documents": sources,
            "latency_ms": round(latency_ms, 2),
            "retrieved_chunks": len(source_docs),
            "contexts": [doc.page_content for doc in source_docs],
        }
        # Keep the query log compact: chunk texts are not logged.
        self._log(question, {k: v for k, v in output.items() if k != "contexts"})
        return output

    def retrieve_only(self, question: str, k: int | None = None) -> list[Any]:
        """Return raw retrieved documents without invoking the LLM."""
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")
        retriever = self._vs.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k or self._top_k},
        )
        return retriever.invoke(question)

    def retrieve_with_scores(self, question: str, k: int | None = None) -> list[tuple[Any, float]]:
        """Return (document, cosine_similarity_score) pairs for a query."""
        return self._vs.similarity_search_with_score(question, k=k or self._top_k)

    def _log(self, question: str, result: dict[str, Any]) -> None:
        """Append query/result pair to JSONL log."""
        entry = {"question": question, **result}
        try:
            with self._log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass


_default_pipeline: RAGPipeline | None = None


def get_pipeline(**kwargs: Any) -> RAGPipeline:
    """Return a module-level singleton pipeline (lazy init)."""
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = RAGPipeline(**kwargs)
    return _default_pipeline


if __name__ == "__main__":
    pipe = RAGPipeline()
    result = pipe.query("What is Python used for?")
    print(result["answer"])
    print("Sources:", result["source_documents"])
    print(f"Latency: {result['latency_ms']:.0f} ms")
