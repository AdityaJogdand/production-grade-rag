# Celery & Langfuse in the RAG System

---

## Celery — Async Document Ingestion

### Why
Ingesting a large document (parse → chunk → embed → DB write) can take 10–60 seconds.
Running that synchronously in the HTTP request would timeout the client and block a FastAPI worker.
Celery offloads the work to a separate background process.

### How it fits together

```
Client
  │
  ▼
POST /documents/upload          (FastAPI)
  │  ├─ streams file to disk    ./uploads/<uuid>_<filename>
  │  ├─ creates Document row    status = pending
  │  └─ returns 202 immediately
  │
  ▼
Redis (broker)
  │  ingest_document task queued
  ▼
Celery Worker
  ├─ 1. parse     PDF/DOCX/TXT → plain text
  ├─ 2. chunk     RecursiveCharacterTextSplitter (1000 chars, 200 overlap)
  ├─ 3. embed     concurrent Gemini API calls (up to 4 batches of 100 in parallel)
  ├─ 4. DB write  chunks saved in batches of 200 (small transactions, flat memory)
  └─ 5. status    Document row updated → completed / failed
```

### Key configuration (`app/worker/celery_app.py`)

| Setting | Value | Reason |
|---|---|---|
| `broker` | Redis | same Redis instance already in the stack |
| `backend` | Redis | stores task results |
| `worker_prefetch_multiplier` | 1 | ingestion is CPU/memory heavy — one task at a time per worker |
| `task_acks_late` | True | message returned to queue if worker crashes mid-task |
| `task_reject_on_worker_lost` | True | pairs with `acks_late` for crash safety |

### Retry logic (`app/worker/tasks.py`)

- Transient errors (API timeout, DB blip) → **retry up to 3×**, 30 s between attempts.
  Temp file is **kept on disk** between retries.
- `FileNotFoundError` → **no retry** (file is permanently gone), document marked `failed`.
- `MaxRetriesExceededError` → document marked `failed`, temp file cleaned up.
- Worker crash → `on_failure` hook in `IngestTask` base class marks the document `failed`.

### Running the worker

```bash
celery -A app.worker.celery_app worker --loglevel=info --concurrency=2
```

`--concurrency=2` = two documents processed in parallel. Tune based on available RAM.

### Polling ingestion status

```bash
GET /documents/{id}
# returns: status (pending | processing | completed | failed), chunk_count
```

---

## Langfuse — Query Observability

### Why
Langfuse gives full visibility into every RAG query: what was retrieved, how chunks were reranked, what the LLM received and returned, and latency at each step.

### How it fits together

```
POST /query/
  │
  ├─ [trace]  rag-query
  │    ├─ [span]       retrieval    → logs chunk_count, first 100 chars of each chunk
  │    ├─ [span]       reranking    → logs top rerank score
  │    └─ [generation] generation   → logs prompt context + final answer
  │
  └─ flushed to Langfuse cloud after response is built
```

Each step is a nested observation inside a single trace per query, so you can see the full pipeline for any request in the Langfuse dashboard.

### Configuration (`.env`)

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com   # or your self-hosted URL
```

Tracing is **fully optional**. If the keys are missing or empty, `get_langfuse()` returns `None` and the query route falls back to a `_noop()` context manager — no errors, no overhead.

### Where the code lives

| File | Purpose |
|---|---|
| `app/observability/tracer.py` | Singleton Langfuse client, lazy-initialised |
| `app/api/routes/query.py` | Wraps retrieval / reranking / generation in named spans |

### What you see in the dashboard

- **Latency** broken down per stage (retrieval vs reranking vs LLM)
- **Retrieved chunks** — content snippets and similarity scores
- **Rerank scores** — how chunks were reordered
- **LLM input/output** — exact prompt context and generated answer
- **Cache hits** — queries served from Redis skip all spans
