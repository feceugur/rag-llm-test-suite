"""Vectorstore builder — embeds knowledge base documents and persists a FAISS index."""

from __future__ import annotations

import os
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_DIR = Path(__file__).parent / "data"
INDEX_DIR = Path(__file__).parent / "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def _load_documents() -> list:
    """Load all .txt files from the data directory."""
    docs = []
    for txt_file in sorted(DATA_DIR.glob("*.txt")):
        loader = TextLoader(str(txt_file), encoding="utf-8")
        loaded = loader.load()
        for doc in loaded:
            doc.metadata["source"] = txt_file.name
        docs.extend(loaded)
    if not docs:
        raise FileNotFoundError(f"No .txt files found in {DATA_DIR}")
    return docs


def _split_documents(docs: list) -> list:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(persist: bool = True) -> FAISS:
    """Build and optionally persist a FAISS vectorstore from the knowledge base."""
    print(f"Loading documents from {DATA_DIR} ...")
    docs = _load_documents()
    print(f"  Loaded {len(docs)} document(s)")

    chunks = _split_documents(docs)
    print(f"  Split into {len(chunks)} chunks")

    print(f"Embedding with {EMBEDDING_MODEL} ...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    print(f"  Built FAISS index with {vectorstore.index.ntotal} vectors")

    if persist:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(INDEX_DIR))
        print(f"  Persisted index to {INDEX_DIR}")

    return vectorstore


def load_vectorstore() -> FAISS:
    """Load a previously built FAISS index from disk."""
    if not INDEX_DIR.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {INDEX_DIR}. Run build_vectorstore() first."
        )
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a configured HuggingFace embeddings instance."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


if __name__ == "__main__":
    build_vectorstore(persist=True)
