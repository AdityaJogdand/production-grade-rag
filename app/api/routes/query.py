from contextlib import contextmanager

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.cache.cache import get_cached, set_cache
from app.cache.semantic_cache import get_semantic_cached, set_semantic_cache
from app.core.logger import logger
from app.db.session import get_db
from app.embeddings.embedder import embed_query
from app.guardrails.exceptions import GuardrailViolation
from app.guardrails.input_guards import run_input_guards
from app.guardrails.output_guards import run_output_guards
from app.llm.generator import generate_answer
from app.observability.tracer import get_langfuse
from app.reranker.reranker import rerank
from app.retrieval.retriever import retrieve_chunks

router = APIRouter(prefix="/query", tags=["Query"])


class QueryRequest(BaseModel):
    query: str


@router.post("/")
def query(request: QueryRequest, http_request: Request, db: Session = Depends(get_db)):
    """
    RAG query endpoint with input/output guardrails.
    """
    q = request.query.strip()

    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # ── 1. Input Guardrails ───────────────────────────────
    client_ip = http_request.client.host if http_request.client else "unknown"
    try:
        run_input_guards(q, client_ip)
    except GuardrailViolation as e:
        logger.warning(f"Input guardrail blocked [{e.guard}]: {e.reason}")
        raise HTTPException(status_code=400, detail={"guard": e.guard, "reason": e.reason})

    # ── 2. Exact cache (free, no API call) ────────────────
    cached = get_cached(q)
    if cached:
        return {**cached, "cached": True}

    # ── 3. Embed query (reused for semantic cache + retrieval) ──
    logger.info(f"Query received: '{q[:80]}'")
    query_vector = embed_query(q)

    # ── 4. Semantic cache (paraphrase-aware) ──────────────
    sem_cached = get_semantic_cached(query_vector)
    if sem_cached:
        return {**sem_cached, "cached": True, "cache_type": "semantic"}

    lf = get_langfuse()

    with lf.start_as_current_observation(name="rag-query", input={"query": q}) if lf else _noop():

        # ── 5. Retrieve top-k chunks (reuse pre-computed embedding) ──
        with lf.start_as_current_observation(name="retrieval", as_type="retriever", input={"query": q}) if lf else _noop():
            chunks = retrieve_chunks(q, db, query_vector=query_vector)
            if lf:
                lf.update_current_span(output={"chunk_count": len(chunks), "chunks": [c["content"][:100] for c in chunks]})

        if not chunks:
            if lf:
                lf.set_current_trace_io(output={"answer": "no chunks found"})
                lf.flush()
            return {
                "query": q,
                "answer": "I don't have enough information to answer that.",
                "sources": [],
                "cached": False,
            }

        # ── 6. Rerank chunks ──────────────────────────────
        with lf.start_as_current_observation(name="reranking", as_type="span", input={"query": q, "chunk_count": len(chunks)}) if lf else _noop():
            ranked_chunks = rerank(q, chunks)
            if lf:
                lf.update_current_span(output={"top_score": ranked_chunks[0]["rerank_score"], "ranked_count": len(ranked_chunks)})

        # ── 7. Generate answer ────────────────────────────
        with lf.start_as_current_observation(name="generation", as_type="generation", input={"query": q, "context_chunks": len(ranked_chunks)}) if lf else _noop():
            answer = generate_answer(q, ranked_chunks)
            if lf:
                lf.update_current_generation(output=answer)

        if lf:
            lf.set_current_trace_io(output={"answer": answer})

    if lf:
        lf.flush()

    # ── 6. Output Guardrails ──────────────────────────────
    try:
        run_output_guards(answer, ranked_chunks)
    except GuardrailViolation as e:
        logger.warning(f"Output guardrail blocked [{e.guard}]: {e.reason}")
        raise HTTPException(status_code=400, detail={"guard": e.guard, "reason": e.reason})

    # ── 7. Build and cache response ───────────────────────
    response = {
        "query": q,
        "answer": answer,
        "sources": [
            {
                "chunk_id": c["chunk_id"],
                "document_id": c["document_id"],
                "chunk_index": c["chunk_index"],
                "score": c["score"],
                "rerank_score": c["rerank_score"],
                "content": c["content"][:200] + "..." if len(c["content"]) > 200 else c["content"],
            }
            for c in ranked_chunks
        ],
        "cached": False,
    }

    set_cache(q, response)
    set_semantic_cache(q, query_vector, response)
    return response


@contextmanager
def _noop():
    """No-op context manager used when Langfuse is disabled."""
    yield None
