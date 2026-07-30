```
██████╗  █████╗  ██████╗
██╔══██╗██╔══██╗██╔════╝
██████╔╝███████║██║  ███╗
██╔══██╗██╔══██║██║   ██║
██║  ██║██║  ██║╚██████╔╝
╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝
  Production-Grade RAG System
```

---

A production-ready Retrieval-Augmented Generation (RAG) pipeline built with FastAPI, PostgreSQL + pgvector, Redis, and Celery. Features async document ingestion, dual-layer semantic + exact caching, input/output guardrails, cross-encoder reranking, and full LLM observability via Langfuse.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [RAG Pipeline](#rag-pipeline)
- [API Reference](#api-reference)
- [Guardrails](#guardrails)
- [Caching Strategy](#caching-strategy)
- [Observability](#observability)
- [Configuration](#configuration)
- [Quick Start](#quick-start)
- [Docker Deployment](#docker-deployment)
- [Performance Benchmarks](#performance-benchmarks)
- [Database Schema](#database-schema)

---

## Architecture Overview

```
                    ┌────────────────────────────────────────────────────┐
                    │                  FastAPI Server                     │
                    │                                                     │
  Client            │  ┌──────────────┐        ┌─────────────────────┐  │
─────────────►      │  │  POST /query │        │ POST /documents/    │  │
                    │  │              │        │       upload        │  │
                    │  └──────┬───────┘        └──────────┬──────────┘  │
                    │         │                            │             │
                    └─────────┼────────────────────────────┼─────────────┘
                              │                            │
               ┌──────────────▼──────────┐     ┌──────────▼──────────┐
               │      Query Pipeline     │     │    Celery Worker    │
               │                         │     │                     │
               │  1. Input Guardrails    │     │  1. Parse           │
               │  2. Exact Cache (Redis) │     │     PDF/DOCX/TXT/MD │
               │  3. Embed Query         │     │  2. Chunk Text      │
               │  4. Semantic Cache      │     │  3. Embed           │
               │  5. Vector Retrieval    │     │     (4x concurrent) │
               │  6. CrossEncoder Rerank │     │  4. Bulk Insert DB  │
               │  7. LLM Generation      │     │  5. Mark Completed  │
               │  8. Output Guardrails   │     │                     │
               │  9. Cache + Return      │     └──────────┬──────────┘
               └──────────┬──────────────┘                │
                          │                               │
        ┌─────────────────┼───────────────────────────────┤
        │                 │                               │
 ┌──────▼──────┐  ┌───────▼────────┐          ┌──────────▼──────┐
 │    Redis    │  │  PostgreSQL    │          │    Gemini API   │
 │             │  │  + pgvector   │          │                 │
 │ Exact Cache │  │                │          │ gemini-embed-   │
 │ Semantic    │  │  Documents     │          │     001         │
 │   Cache     │  │  Chunks        │          │  (3072-dim)     │
 │ Rate Limit  │  │  Vectors       │          └─────────────────┘
 └─────────────┘  └────────────────┘
                                              ┌─────────────────┐
                                              │  Ollama (local) │
                                              │  Llama 3.2      │
                                              │  LLM Generation │
                                              └─────────────────┘

                                              ┌─────────────────┐
                                              │ Qwen3-Reranker  │
                                              │    -0.6B        │
                                              │ CrossEncoder    │
                                              └─────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI |
| Database | PostgreSQL 17 + pgvector 0.8.5 |
| Cache | Redis 8 |
| Task Queue | Celery |
| Embeddings | Google Gemini `gemini-embedding-001` (3072-dim) |
| LLM | Llama 3.2 via Ollama (local) |
| Reranker | `Qwen3-Reranker-0.6B` (CrossEncoder) |
| Observability | Langfuse (cloud tracing) |
| ORM | SQLAlchemy 2.0 |
| Containerization | Docker + Docker Compose |
| Settings | Pydantic Settings (env-driven) |
| Logging | Loguru |

---

## Project Structure

```
production_grade_rag_system/
├── app/
│   ├── main.py                    # FastAPI app, lifespan startup, /health
│   ├── core/
│   │   ├── config.py              # Pydantic settings (env-driven)
│   │   └── logger.py              # Structured logger
│   ├── api/
│   │   └── routes/
│   │       ├── documents.py       # Upload + status polling endpoints
│   │       └── query.py           # Full RAG query pipeline
│   ├── db/
│   │   ├── models.py              # Document + Chunk SQLAlchemy models
│   │   ├── database.py            # Engine setup
│   │   └── session.py             # Session factory + FastAPI dependency
│   ├── ingestion/
│   │   ├── parsers.py             # PDF (PyMuPDF), DOCX, TXT/MD parsers
│   │   └── chunker.py             # RecursiveCharacterTextSplitter
│   ├── embeddings/
│   │   └── embedder.py            # Gemini embedding client (batch=100/req)
│   ├── retrieval/
│   │   └── retriever.py           # pgvector cosine distance, top_k=5
│   ├── reranker/
│   │   └── reranker.py            # Qwen3-Reranker-0.6B CrossEncoder
│   ├── llm/
│   │   └── generator.py           # Llama 3.2 via Ollama REST
│   ├── cache/
│   │   ├── cache.py               # Exact match Redis cache (TTL=3600s)
│   │   └── semantic_cache.py      # Cosine similarity cache (threshold=0.80)
│   ├── guardrails/
│   │   ├── input_guards.py        # Length, injection, PII, rate limit
│   │   ├── output_guards.py       # Toxicity, PII leakage, hallucination
│   │   └── exceptions.py          # GuardrailViolation exception
│   ├── observability/
│   │   └── tracer.py              # Langfuse integration (optional)
│   └── worker/
│       ├── celery_app.py          # Celery app definition
│       └── tasks.py               # ingest_document task (parse/chunk/embed/store)
├── docker-compose.yml             # Full stack: postgres, redis, api, worker
├── Dockerfile
├── requirements.txt
└── .env                           # Environment variables (not committed)
```

---

## RAG Pipeline

### Document Ingestion (Async Background)

```
POST /documents/upload
        │
        ▼
  Validate file extension (.pdf, .docx, .txt, .md)
        │
        ▼
  Stream-write to disk (1 MB chunks, max 200 MB)
        │
        ▼
  Create Document record in Postgres (status=pending)
        │
        ▼
  Dispatch Celery task → respond 202 immediately
        │
  ┌─────────────────────────────────┐
  │         Celery Worker           │
  │                                 │
  │  1. Parse raw text              │
  │     PyMuPDF / python-docx       │
  │     / plain text reader         │
  │             │                   │
  │  2. Chunk text                  │
  │     RecursiveCharacterTextSplit │
  │     chunk_size=1000, overlap=200│
  │             │                   │
  │  3. Embed chunks concurrently   │
  │     Gemini gemini-embedding-001 │
  │     batches of 100, 4 threads   │
  │     → 3072-dim float vectors    │
  │             │                   │
  │  4. Bulk insert Chunk rows      │
  │     DB_BATCH_SIZE=200           │
  │             │                   │
  │  5. Mark status=completed       │
  │     Auto-retry on failure       │
  │     max 3x, delay 30s           │
  └─────────────────────────────────┘
```

### Query Pipeline

```
POST /query/  {"query": "..."}
        │
        ▼
  [1] Input Guardrails
      - Max length: 1000 chars
      - Prompt injection regex (15+ patterns)
      - PII detection (email, phone, CC, SSN, IP)
      - Rate limit: 20 req/60s per IP (Redis)
        │
        ▼
  [2] Exact Cache Lookup (Redis)
      SHA-256 key match → return instantly (~32ms)
        │
        ▼
  [3] Embed Query
      Gemini gemini-embedding-001 → 3072-dim vector
        │
        ▼
  [4] Semantic Cache Lookup (Redis)
      Cosine similarity vs stored embeddings
      Threshold >= 0.80 → paraphrase cache hit
        │
        ▼
  [5] Vector Retrieval (pgvector)
      Cosine distance on 3072-dim vectors
      Returns top_k=5 nearest chunks
        │
        ▼
  [6] Cross-Encoder Reranking
      Qwen3-Reranker-0.6B
      Re-scores and reorders retrieved chunks
        │
        ▼
  [7] LLM Generation (Ollama)
      Llama 3.2 on localhost:11434
      Grounded prompt with reranked context
        │
        ▼
  [8] Output Guardrails
      - Toxicity keyword scan
      - PII leakage (email, SSN, credit card)
      - Hallucination check (vocab overlap >= 8%)
        │
        ▼
  [9] Cache + Return
      Write to exact cache + semantic cache (TTL=3600s)
      Return structured JSON with sources + scores
```

---

## API Reference

### Health Check

```
GET /health
```

Response:
```json
{
  "status": "healthy",
  "services": {
    "postgres": "ok",
    "redis": "ok"
  }
}
```

---

### Upload Document

```
POST /documents/upload
Content-Type: multipart/form-data
```

| Field | Type | Description |
|---|---|---|
| `file` | File | PDF, DOCX, TXT, or MD — max 200 MB |

Response `202 Accepted`:
```json
{
  "id": 1,
  "filename": "iso27001.pdf",
  "file_type": "pdf",
  "size_mb": 2.45,
  "status": "pending",
  "created_at": "2026-07-22T10:00:00",
  "message": "Document queued for ingestion. Poll GET /documents/{id} for status."
}
```

---

### Get Document Status

```
GET /documents/{document_id}
```

Response `200 OK`:
```json
{
  "id": 1,
  "filename": "iso27001.pdf",
  "file_type": "pdf",
  "size_mb": 2.45,
  "status": "completed",
  "chunk_count": 52,
  "created_at": "2026-07-22T10:00:00",
  "updated_at": "2026-07-22T10:00:45"
}
```

Status lifecycle: `pending` → `processing` → `completed` / `failed`

---

### Query

```
POST /query/
Content-Type: application/json
```

Request:
```json
{
  "query": "What are the access control requirements in ISO 27001?"
}
```

Response `200 OK`:
```json
{
  "query": "What are the access control requirements in ISO 27001?",
  "answer": "ISO 27001 requires organizations to implement access control policies...",
  "sources": [
    {
      "chunk_id": 12,
      "document_id": 1,
      "chunk_index": 11,
      "score": 0.73,
      "rerank_score": 4.91,
      "content": "Access control policies shall be established..."
    }
  ],
  "cached": false
}
```

Cache hit response includes:
```json
{
  "cached": true,
  "cache_type": "semantic"
}
```

Interactive API docs: `http://localhost:8000/docs`
ReDoc: `http://localhost:8000/redoc`

---

## Guardrails

### Input Guardrails

| Guard | Description |
|---|---|
| **Length** | Blocks queries over 1,000 characters |
| **Prompt Injection** | Regex scan for 15+ jailbreak/injection patterns (ignore previous instructions, act as, roleplay as, etc.) |
| **PII Detection** | Blocks queries containing email, phone, credit card, SSN, or IP address |
| **Rate Limit** | 20 requests per 60 seconds per IP via Redis sliding window counter |

### Output Guardrails

| Guard | Description |
|---|---|
| **Toxicity** | Keyword scan for harmful content in LLM output |
| **PII Leakage** | Detects email, SSN, or credit card accidentally present in generated answer |
| **Hallucination** | Vocabulary overlap check: answer words must share >= 8% overlap with retrieved chunk words |

All violations return `HTTP 400`:
```json
{
  "guard": "prompt_injection",
  "reason": "Query contains a prompt injection pattern and cannot be processed."
}
```

---

## Caching Strategy

### Layer 1 — Exact Cache (Redis)

- Key: SHA-256 hash of the normalized query string
- Zero API calls on hit
- TTL: 3600 seconds (configurable)

### Layer 2 — Semantic Cache (Redis)

- Stores `{query, embedding, response}` per entry
- On new query: scans stored embeddings, computes cosine similarity
- **Threshold: 0.80** — treats paraphrased queries as identical
- Example: "What is ISO 27001?" and "Explain ISO 27001 to me" can share a cached response
- TTL: 3600 seconds (same as exact cache)

Cache lookup order: `Exact Match → Semantic Match → Full Pipeline`

---

## Observability

Langfuse integration traces the full query pipeline with named spans:

| Span | Type | Captures |
|---|---|---|
| `rag-query` | trace root | full query input + final answer output |
| `retrieval` | retriever | chunk count, first 100 chars per chunk |
| `reranking` | span | top rerank score, ranked count |
| `generation` | generation | number of context chunks, LLM output |

Langfuse is fully optional — all tracing degrades to a no-op if keys are not configured.

```env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

---

## Configuration

All settings are driven by `.env` / environment variables via Pydantic Settings:

```env
# App
APP_NAME=production-rag
APP_ENV=development
DEBUG=true

# PostgreSQL
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=rag_db
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=your_password

# Redis
REDIS_HOST=localhost
REDIS_PORT=6379

# Google Gemini
GOOGLE_API_KEY=your_gemini_api_key

# RAG Parameters
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5
CACHE_TTL=3600

# Ingestion
UPLOADS_DIR=./uploads
MAX_FILE_SIZE_MB=200

# Langfuse (optional)
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Docker + Docker Compose
- [Ollama](https://ollama.com) with `llama3.2` pulled
- Google Gemini API key

### 1. Clone and configure

```bash
git clone <repo-url>
cd production_grade_rag_system
cp .env.example .env
# Edit .env — add your GOOGLE_API_KEY at minimum
```

### 2. Start infrastructure

```bash
docker compose up postgres redis -d
```

### 3. Set up Python environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Pull and serve the LLM

```bash
ollama pull llama3.2
ollama serve   # listens on localhost:11434
```

### 5. Start the API server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Tables are auto-created via SQLAlchemy on first startup.

### 6. Start the Celery worker (separate terminal)

```bash
celery -A app.worker.celery_app worker --loglevel=info --concurrency=4
```

### 7. Upload a document and query

```bash
# Upload
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@your_document.pdf"

# Poll status
curl http://localhost:8000/documents/1

# Query once status is 'completed'
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query": "Your question here"}'
```

---

## Docker Deployment

Full stack (API + worker + Postgres + Redis) via Docker Compose:

```bash
docker compose up --build -d
```

Services:

| Service | Container | Port | Description |
|---|---|---|---|
| FastAPI | `rag_api` | 8000 | REST API server |
| Celery Worker | `rag_worker` | — | Background ingestion worker (4 concurrent) |
| PostgreSQL + pgvector | `rag_postgres` | 5432 | Vector database |
| Redis | `rag_redis` | 6379 | Cache + message broker |

All services have health checks and `restart: unless-stopped`. The API and worker containers wait for healthy Postgres and Redis before starting.

> Ollama must run on the host machine. Containers connect to it via `host.docker.internal:11434`.

---

## Performance Benchmarks

Measured on M-series Mac with ISO 27001 documents (152 chunks across 3 documents):

| Operation | Latency |
|---|---|
| Cold query (full pipeline) | ~11–16 seconds |
| Exact cache hit | ~32 ms |
| Semantic cache hit | ~32 ms |
| Document upload (async dispatch) | ~90 ms |

| Metric | Value |
|---|---|
| Embedding dimensions | 3,072 |
| Embedding batch size | 100 chunks/request |
| Concurrent embedding workers | 4 threads |
| Top retrieval cosine similarity | 0.70–0.75 |
| Top reranker score (Qwen3) | 3.6–5.1 |
| Semantic cache speedup | ~500x vs cold query |
| Semantic similarity threshold | 0.80 |

---

## Supported File Types

| Format | Parser |
|---|---|
| PDF | PyMuPDF |
| DOCX | python-docx |
| TXT / MD | Plain text reader |

Maximum file size: **200 MB** (streamed in 1 MB chunks, never fully loaded into RAM)

---

## Database Schema

```
documents
  id            SERIAL PRIMARY KEY
  filename      TEXT
  file_type     TEXT                         -- pdf, docx, txt, md
  file_size_mb  FLOAT
  status        ENUM                         -- pending, processing, completed, failed
  chunk_count   INT
  created_at    TIMESTAMP
  updated_at    TIMESTAMP

chunks
  id            SERIAL PRIMARY KEY
  document_id   INT REFERENCES documents(id)
  chunk_index   INT
  content       TEXT
  embedding     VECTOR(3072)                 -- pgvector, cosine distance
  content_tsv   TSVECTOR                     -- full-text search index (GIN)
  created_at    TIMESTAMP
```

Vector similarity uses the `<=>` cosine distance operator via pgvector for approximate nearest-neighbor search.
