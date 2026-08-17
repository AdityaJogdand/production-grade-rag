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

A production-ready Retrieval-Augmented Generation pipeline built with FastAPI, PostgreSQL + pgvector, Redis, and Celery. Features async document ingestion, dual-layer semantic + exact caching, input/output guardrails, cross-encoder reranking, and full LLM observability via Langfuse.

---

## Why I Built This

Most RAG tutorials stop at "embed → retrieve → generate." That's fine for demos, but it breaks in production for three reasons I kept running into:

1. **Retrieval quality degrades with scale.** Bi-encoder embeddings retrieve by semantic similarity but can't compare a query against multiple passages jointly — they have no cross-attention. This causes relevant chunks to get buried by superficially similar ones.
2. **LLM calls are expensive and slow.** A naive pipeline hits the LLM on every request. Paraphrased versions of the same question ("What is ISO 27001?" vs "Explain ISO 27001") get treated as entirely different queries.
3. **There's no production safety layer.** Nothing stops prompt injection, PII leakage in outputs, or hallucinated answers that have zero grounding in the retrieved context.

This project is my attempt to build a RAG system that addresses all three — with every design decision backed by a paper.

---

## Key Design Decisions & Research Basis

### 1. Hybrid Retrieval with RRF Fusion (not just vector search)

Pure vector search misses exact-match queries (e.g. a specific clause number in a legal document). Pure BM25 misses semantic paraphrases. I combined both and fused their rankings using **Reciprocal Rank Fusion**.

> *"RRF requires no tuning, and consistently equals or outperforms the best individual system in terms of nDCG, Precision, and MAP."*
> — Cormack, Clarke & Buettcher, **Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods**, SIGIR 2009

The key insight: instead of trying to calibrate scores across two different retrieval systems (which have incompatible scales), RRF only uses rank positions. A document ranked 3rd by BM25 and 5th by vector search scores better than one ranked 1st by only one method.

### 2. Cross-Encoder Reranking (Qwen3-Reranker-0.6B)

The retriever (bi-encoder) embeds query and document independently — fast, but no cross-attention between them. The reranker (cross-encoder) concatenates query + document as a single input and scores relevance jointly. Slower but far more accurate as a second stage.

> *"Cross-encoders significantly outperform bi-encoders on passage re-ranking, at the cost of higher latency. The two-stage retrieve-then-rerank pipeline retains bi-encoder speed while recovering cross-encoder accuracy."*
> — Reimers & Gurevych, **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks**, EMNLP 2019

I used Qwen3-Reranker-0.6B specifically because it was the smallest model that held up on the MS MARCO reranking benchmark while being runnable locally without a GPU.

### 3. Dual-Layer Semantic Caching (not just exact match)

Exact cache (SHA-256 key match) handles repeated identical queries. But users rephrase questions constantly. I added a semantic cache layer that embeds each incoming query and checks cosine similarity against cached query embeddings.

> The semantic caching approach is based on the observation from **GPTCache** (Bang et al., 2023) that a large fraction of LLM queries in production are semantically equivalent paraphrases. They found cache hit rates of 30–60% on real user logs with a similarity threshold of 0.8.

Threshold of 0.80 was chosen empirically — below 0.75 you get false positives (different questions getting the same answer), above 0.85 you miss too many paraphrases to be useful.

### 4. Hallucination Detection via Vocabulary Overlap

The output guardrail checks that the generated answer shares >= 8% vocabulary with the retrieved chunks. This is a lightweight proxy for grounding — if the LLM is making things up, its output vocabulary diverges from the source context.

> This is a simplified version of the faithfulness metric from **RAGAS** (Es et al., 2023), which decomposes answers into atomic claims and verifies each claim against the retrieved context. Full claim decomposition was out of scope here, but the vocabulary overlap heuristic catches the most obvious hallucination cases.

### 5. Chunking Strategy (RecursiveCharacterTextSplitter, 1000/200)

Chunk size affects retrieval quality in non-obvious ways. Too small = context fragmentation (the answer spans multiple chunks, none of which scores high alone). Too large = the relevant sentence is diluted by surrounding noise.

> **Lost in the Middle** (Liu et al., 2023) showed that LLMs perform worst on information placed in the middle of long contexts. This motivated keeping chunks small enough that the relevant information is never buried, and using overlap=200 to prevent answers from being split across chunk boundaries.

chunk_size=1000, overlap=200 was the sweet spot for the ISO 27001 test corpus — large enough to contain complete clauses, small enough that retrieval scores stay discriminative.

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
               │  5. Hybrid Retrieval    │     │     (4x concurrent) │
               │     (Vector + BM25 RRF) │     │  4. Bulk Insert DB  │
               │  6. CrossEncoder Rerank │     │  5. Mark Completed  │
               │  7. LLM Generation      │     │                     │
               │  8. Output Guardrails   │     └──────────┬──────────┘
               │  9. Cache + Return      │                │
               └──────────┬──────────────┘                │
                          │                               │
        ┌─────────────────┼───────────────────────────────┤
        │                 │                               │
 ┌──────▼──────┐  ┌───────▼────────┐          ┌──────────▼──────┐
 │    Redis    │  │  PostgreSQL    │          │    Gemini API   │
 │             │  │  + pgvector    │          │                 │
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

| Layer | Technology | Why this over alternatives |
|---|---|---|
| API Framework | FastAPI | Async-native; critical for non-blocking Celery dispatch and concurrent embedding calls |
| Database | PostgreSQL 17 + pgvector 0.8.5 | pgvector's `<=>` cosine operator handles ANN search without a separate vector DB; simpler ops |
| Cache | Redis 8 | Dual-purpose: exact/semantic cache store + Celery message broker + rate limit counter |
| Task Queue | Celery | Decouples 200MB document ingestion from the API response cycle |
| Embeddings | Google Gemini `gemini-embedding-001` (3072-dim) | Highest MTEB score among accessible embedding APIs at time of build |
| LLM | Llama 3.2 via Ollama (local) | Zero inference cost; no data leaves the machine |
| Reranker | `Qwen3-Reranker-0.6B` (CrossEncoder) | Smallest model competitive on MS MARCO; runs on CPU in acceptable latency |
| Observability | Langfuse | Open-source LLM tracing with span-level latency + cost breakdown |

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
│   │   └── retriever.py           # pgvector cosine + BM25 with RRF fusion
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
│       └── tasks.py               # ingest_document task
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env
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
  │             │                   │
  │  2. Chunk text                  │
  │     RecursiveCharacterTextSplit │
  │     chunk_size=1000, overlap=200│
  │     (see Liu et al. 2023)       │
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
      Threshold >= 0.80 (Bang et al. 2023 / GPTCache)
        │
        ▼
  [5] Hybrid Retrieval (pgvector + BM25)
      Scores fused via RRF (Cormack et al. 2009)
      Returns top_k=5 candidates
        │
        ▼
  [6] Cross-Encoder Reranking
      Qwen3-Reranker-0.6B (Reimers & Gurevych 2019)
      Joint query-document scoring via cross-attention
        │
        ▼
  [7] LLM Generation (Ollama)
      Llama 3.2 on localhost:11434
      Grounded prompt with reranked context
        │
        ▼
  [8] Output Guardrails
      - Toxicity keyword scan
      - PII leakage detection
      - Hallucination: vocab overlap >= 8%
        (lightweight proxy for RAGAS faithfulness,
         Es et al. 2023)
        │
        ▼
  [9] Cache + Return
      Write to exact + semantic cache (TTL=3600s)
      Return structured JSON with sources + scores
```

---

## Guardrails

### Input Guardrails

| Guard | Description |
|---|---|
| **Length** | Blocks queries over 1,000 characters |
| **Prompt Injection** | Regex scan for 15+ jailbreak/injection patterns |
| **PII Detection** | Blocks queries containing email, phone, credit card, SSN, or IP address |
| **Rate Limit** | 20 requests per 60 seconds per IP via Redis sliding window |

### Output Guardrails

| Guard | Description | Research Basis |
|---|---|---|
| **Toxicity** | Keyword scan for harmful content | — |
| **PII Leakage** | Detects PII accidentally present in generated answer | — |
| **Hallucination** | Vocabulary overlap >= 8% between answer and retrieved chunks | Simplified from RAGAS faithfulness metric (Es et al., 2023) |

---

## Caching Strategy

### Layer 1 — Exact Cache (Redis)
- Key: SHA-256 hash of normalized query string
- Zero API calls, zero embedding on hit (~32ms)
- TTL: 3600s

### Layer 2 — Semantic Cache (Redis)
- Motivated by GPTCache (Bang et al., 2023): 30–60% of production LLM queries are paraphrased repeats
- Stores `{query, embedding, response}` per cache entry
- On new query: cosine similarity scan over stored embeddings
- **Threshold: 0.80** — treats paraphrased queries as identical
- Provides ~500x speedup vs cold pipeline

Cache lookup order: `Exact Match → Semantic Match → Full Pipeline`

---

## Observability

Langfuse traces the full query pipeline with named spans:

| Span | Captures |
|---|---|
| `rag-query` | Full query input + final answer |
| `retrieval` | Chunk count, top scores, first 100 chars per chunk |
| `reranking` | Top rerank score, ranked count |
| `generation` | Number of context chunks, LLM output, latency |

Langfuse is fully optional — all tracing degrades to a no-op if keys are absent.

---

## Performance Benchmarks

Evaluated on ISO 27001 documents (152 chunks across 3 documents) on M-series Mac:

| Operation | Latency |
|---|---|
| Cold query (full pipeline) | ~11–16 seconds |
| Exact cache hit | ~32 ms |
| Semantic cache hit | ~32 ms |
| Document upload (async dispatch) | ~90 ms |

| Metric | Value |
|---|---|
| Retrieval benchmark (25 queries) | MRR = 0.96, Precision@5 = 0.50 |
| Embedding dimensions | 3,072 |
| Semantic cache speedup | ~500x vs cold query |
| Top reranker score (Qwen3) | 3.6–5.1 |
| Semantic similarity threshold | 0.80 |

---

## Configuration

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

```bash
# 1. Clone and configure
git clone <repo-url>
cd production_grade_rag_system
cp .env.example .env  # add GOOGLE_API_KEY

# 2. Start infrastructure
docker compose up postgres redis -d

# 3. Set up Python environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 4. Pull and serve the LLM
ollama pull llama3.2 && ollama serve

# 5. Start API server
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 6. Start Celery worker (separate terminal)
celery -A app.worker.celery_app worker --loglevel=info --concurrency=4

# 7. Upload and query
curl -X POST http://localhost:8000/documents/upload -F "file=@your_doc.pdf"
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query": "Your question here"}'
```

---

## Docker Deployment

```bash
docker compose up --build -d
```

| Service | Port | Description |
|---|---|---|
| FastAPI (`rag_api`) | 8000 | REST API server |
| Celery Worker (`rag_worker`) | — | Background ingestion (4 concurrent) |
| PostgreSQL + pgvector (`rag_postgres`) | 5432 | Vector database |
| Redis (`rag_redis`) | 6379 | Cache + message broker |

> Ollama must run on the host machine. Containers connect via `host.docker.internal:11434`.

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
  embedding     VECTOR(3072)                 -- pgvector cosine distance (<=>)
  content_tsv   TSVECTOR                     -- BM25 full-text index (GIN)
  created_at    TIMESTAMP
```

---

## References

- Cormack, G., Clarke, C., & Buettcher, S. (2009). **Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.** *SIGIR 2009.* — RRF fusion for hybrid retrieval
- Reimers, N., & Gurevych, I. (2019). **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.** *EMNLP 2019.* — Cross-encoder vs bi-encoder reranking
- Liu, N. F., et al. (2023). **Lost in the Middle: How Language Models Use Long Contexts.** *TACL 2023.* — Chunking strategy and context window placement
- Es, S., et al. (2023). **RAGAS: Automated Evaluation of Retrieval Augmented Generation.** *arXiv 2309.15217.* — Faithfulness metric and hallucination detection
- Bang, Y., et al. (2023). **GPTCache: A Data or Cache for Large Language Models.** *arXiv 2306.02388.* — Semantic caching design and threshold selection
