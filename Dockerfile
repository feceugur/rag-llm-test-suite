# ── Stage 1: base dependencies ────────────────────────────────────────────────
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System deps required by sentence-transformers and FAISS
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        git \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: install Ollama ────────────────────────────────────────────────────
FROM base AS ollama-stage

# Install Ollama CLI
RUN curl -fsSL https://ollama.com/install.sh | sh

# ── Stage 3: Python dependencies ─────────────────────────────────────────────
FROM ollama-stage AS deps

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Pre-download HuggingFace embedding model so the container is self-contained
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# ── Stage 4: application ──────────────────────────────────────────────────────
FROM deps AS app

COPY . .

# Build FAISS index from knowledge base
# (Ollama must be running for pipeline; vectorstore uses only local embeddings)
RUN python -c "from rag_app.vectorstore import build_vectorstore; build_vectorstore(persist=True)"

# Expose Ollama default port
EXPOSE 11434

# Entrypoint: start Ollama in background, pull model, then run tests
COPY docker-entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["pytest", "tests/", "--alluredir=reports/allure-results", "-v"]
