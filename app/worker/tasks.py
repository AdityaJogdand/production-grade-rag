import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from celery import Task
from celery.utils.log import get_task_logger
from sqlalchemy import func

from app.db.models import Chunk, Document, DocumentStatus
from app.db.session import SessionLocal
from app.embeddings.embedder import BATCH_SIZE, _get_client
from app.ingestion.chunker import chunk_text
from app.ingestion.parsers import parse_document
from app.worker.celery_app import celery_app
from google.genai import types

logger = get_task_logger(__name__)

# How many chunks to insert per DB transaction
DB_BATCH_SIZE = 200
# How many embedding API calls to fire concurrently
EMBED_WORKERS = 4


def _embed_batch(batch: list[str], batch_index: int) -> tuple[int, list[list[float]]]:
    """Embed a single batch; returns (batch_index, embeddings) for ordered assembly."""
    client = _get_client()
    response = client.models.embed_content(
        model="models/gemini-embedding-001",
        contents=batch,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    return batch_index, [e.values for e in response.embeddings]


def embed_texts_concurrent(texts: list[str]) -> list[list[float]]:
    """
    Split texts into batches of BATCH_SIZE and embed them concurrently
    using a thread pool. Returns embeddings in the same order as inputs.
    """
    batches = [texts[i : i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]
    results: dict[int, list[list[float]]] = {}

    with ThreadPoolExecutor(max_workers=min(EMBED_WORKERS, len(batches))) as pool:
        futures = {
            pool.submit(_embed_batch, batch, idx): idx
            for idx, batch in enumerate(batches)
        }
        for future in as_completed(futures):
            idx, embeddings = future.result()
            results[idx] = embeddings
            logger.info(f"Embedded batch {idx + 1}/{len(batches)} ({len(embeddings)} vectors)")

    # Reassemble in order
    all_embeddings: list[list[float]] = []
    for i in range(len(batches)):
        all_embeddings.extend(results[i])
    return all_embeddings


class IngestTask(Task):
    """Base task class that marks the document as failed on unhandled errors."""

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        doc_id = args[0] if args else kwargs.get("document_id")
        if doc_id is None:
            return
        db = SessionLocal()
        try:
            doc = db.get(Document, doc_id)
            if doc:
                doc.status = DocumentStatus.failed
                db.commit()
                logger.error(f"Document id={doc_id} marked failed due to: {exc}")
        finally:
            db.close()


@celery_app.task(
    bind=True,
    base=IngestTask,
    name="ingest_document",
    max_retries=3,
    default_retry_delay=30,  # seconds
)
def ingest_document(self, document_id: int, file_path: str, file_type: str):
    """
    Background task that fully ingests a document:
      1. Parse raw text from saved file
      2. Chunk text
      3. Embed chunks concurrently
      4. Write chunks to DB in batches
      5. Mark document completed / failed
    """
    db = SessionLocal()
    retrying = False
    try:
        doc = db.get(Document, document_id)
        if doc is None:
            logger.error(f"Document id={document_id} not found — aborting")
            return

        # ── 1. Parse ─────────────────────────────────────────
        logger.info(f"[doc={document_id}] Parsing {file_path}")
        doc.status = DocumentStatus.processing
        db.commit()

        with open(file_path, "rb") as f:
            file_bytes = f.read()

        text = parse_document(file_bytes, file_type)
        logger.info(f"[doc={document_id}] Parsed {len(text):,} characters")

        # ── 2. Chunk ──────────────────────────────────────────
        chunks = chunk_text(text)
        logger.info(f"[doc={document_id}] {len(chunks)} chunks produced")

        if not chunks:
            raise ValueError("No chunks produced from document")

        # ── 3. Embed (concurrent batches) ────────────────────
        logger.info(f"[doc={document_id}] Embedding {len(chunks)} chunks ({EMBED_WORKERS} concurrent batches)")
        embeddings = embed_texts_concurrent(chunks)
        logger.info(f"[doc={document_id}] Embedding complete: {len(embeddings)} vectors")

        # ── 4. Write chunks to DB in batches ─────────────────
        total_saved = 0
        for batch_start in range(0, len(chunks), DB_BATCH_SIZE):
            batch_chunks = chunks[batch_start : batch_start + DB_BATCH_SIZE]
            batch_embeddings = embeddings[batch_start : batch_start + DB_BATCH_SIZE]

            chunk_rows = [
                Chunk(
                    document_id=document_id,
                    chunk_index=batch_start + i,
                    content=chunk,
                    embedding=embedding,
                    content_tsv=func.to_tsvector("english", chunk),
                )
                for i, (chunk, embedding) in enumerate(zip(batch_chunks, batch_embeddings))
            ]
            db.bulk_save_objects(chunk_rows)
            db.commit()
            total_saved += len(chunk_rows)
            logger.info(
                f"[doc={document_id}] Saved batch {batch_start // DB_BATCH_SIZE + 1}: "
                f"{total_saved}/{len(chunks)} chunks"
            )

        # ── 5. Mark completed ─────────────────────────────────
        doc.status = DocumentStatus.completed
        doc.chunk_count = len(chunks)
        db.commit()
        logger.info(f"[doc={document_id}] Ingestion complete — {len(chunks)} chunks stored")

    except Exception as exc:
        db.rollback()
        logger.error(f"[doc={document_id}] Ingestion failed: {exc}")

        # FileNotFoundError is permanent — the upload is gone, don't retry
        if not isinstance(exc, FileNotFoundError):
            try:
                retrying = True
                raise self.retry(exc=exc)
            except self.MaxRetriesExceededError:
                retrying = False

        doc = db.get(Document, document_id)
        if doc:
            doc.status = DocumentStatus.failed
            db.commit()
    finally:
        db.close()
        # Only clean up the file when we are NOT going to retry.
        # If retrying=True the file must stay on disk for the next attempt.
        if not retrying and os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"[doc={document_id}] Cleaned up temp file {file_path}")