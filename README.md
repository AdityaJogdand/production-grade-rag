# Production-Grade RAG System

A fully local, production-ready Retrieval-Augmented Generation (RAG) system built with FastAPI, PostgreSQL/pgvector, Redis, and Celery.

## Architecture

```
Document Upload
      │
      ▼
Celery Worker ──► Parse (PDF/DOCX/TXT)
                      │
                      ▼
               Text Chunking (1000 chars, 200 overlap)
                      │
                      ▼
               Gemini Embeddings (3072d)
                      │
                      ▼
               PostgreSQL + pgvector + tsvector

Query
  │
  ├─► Input Guardrails (PII, injection, rate limit)
  │
  ├─► Redis Cache (hit → return in ~138ms)
  │
  ├─► Hybrid Search
  │     ├── Vector Search  (pgvector cosine)
  │     └── Keyword Search (tsvector full-text)
  │           └── RRF Fusion → top-5 chunks
  │
  ├─► Reranker (Qwen3-Reranker-0.6B CrossEncoder)
  │
  ├─► LLM Generation (Llama 3.2 via Ollama)
  │
  └─► Output Guardrails (toxicity, PII, hallucination)
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API | FastAPI |
| Database | PostgreSQL 17 + pgvector 0.8 |
| Vector search | pgvector (cosine similarity) |
| Keyword search | PostgreSQL tsvector + GIN index |
| Embeddings | Gemini gemini-embedding-001 (3072d) |
| Reranker | Qwen3-Reranker-0.6B (CrossEncoder) |
| LLM | Llama 3.2 via Ollama (local) |
| Cache | Redis (SHA-256 keyed, TTL=3600s) |
| Async worker | Celery + Redis broker |
| Observability | Langfuse tracing |
| Logging | Loguru |

## Performance

| Metric | Value |
|--------|-------|
| Cold query latency (p50) | ~11s (local CPU inference) |
| Cached query latency (p50) | 138ms |
| Cache speedup | 82x |
| Retrieval MRR | 0.96 (25-query benchmark) |
| Retrieval Precision@5 | 0.50 (25-query benchmark) |

## Prerequisites

- Python 3.11+
- Docker + Docker Compose
- [Ollama](https://ollama.com) with Llama 3.2 pulled
- Google API key (for Gemini embeddings)

## Quick Start

### 1. Clone and configure

```bash
git clone <repo-url>
cd production_grade_rag_system

cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

### 2. Start infrastructure

```bash
docker compose up postgres redis -d
```

### 3. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install uv
uv pip install -e .
```

### 4. Run database migrations

```bash
alembic upgrade head
```

### 5. Pull and start Ollama LLM

```bash
ollama pull llama3.2
ollama serve  # runs on localhost:11434
```

### 6. Start the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 7. Start the Celery worker (separate terminal)

```bash
celery -A app.worker.celery_app worker --loglevel=info --concurrency=4
```

### Full Docker deployment

```bash
docker compose up -d
```

> Note: Ollama must run on the host machine. The `api` and `worker` containers connect to it via `host.docker.internal:11434`.

## API Endpoints

### Upload a document

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@paper.pdf"
```

Response:
```json
{
  "document_id": "uuid",
  "status": "processing",
  "message": "Document queued for ingestion"
}
```

### Check ingestion status

```bash
curl http://localhost:8000/documents/{document_id}
```

### Query the RAG system

```bash
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query": "What is multi-head attention?"}'
```

Response:
```json
{
  "query": "What is multi-head attention?",
  "answer": "Multi-head attention allows the model to...",
  "sources": [...],
  "cached": false
}
```

### Health check

```bash
curl http://localhost:8000/health
```

## Supported File Types

| Format | Parser |
|--------|--------|
| PDF | PyMuPDF |
| DOCX | python-docx |
| TXT / MD | Plain text |

Maximum file size: 200MB (streamed, async ingestion)

## Guardrails

**Input:**
- Query length limit (1000 chars)
- Prompt injection detection (15 regex patterns)
- PII detection (email, phone, credit card, SSN, IP)
- Rate limiting (20 requests/60s per IP via Redis)

**Output:**
- Toxicity filter
- PII leakage detection
- Hallucination check (vocabulary overlap threshold)

## Observability

Set Langfuse keys in `.env` to enable end-to-end tracing:

```
LANGFUSE_PUBLIC_KEY=pk-...
LANGFUSE_SECRET_KEY=sk-...
```

Traces include: retrieval span, reranking span, generation span.

## Project Structure

```
app/
├── api/routes/        # FastAPI endpoints (upload, query)
├── cache/             # Redis cache layer
├── core/              # Config, logger
├── db/                # SQLAlchemy models, migrations
├── embeddings/        # Gemini embedding client
├── guardrails/        # Input + output safety checks
├── ingestion/         # Parsers + chunker
├── llm/               # Ollama LLM generator
├── observability/     # Langfuse tracer
├── reranker/          # Qwen3 CrossEncoder
├── retrieval/         # Hybrid search (vector + keyword + RRF)
└── worker/            # Celery async ingestion worker
alembic/               # Database migrations
```
