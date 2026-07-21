from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.cache.cache import get_cached, set_cache
from app.core.logger import logger
from app.db.session import get_db
from app.llm.generator import generate_answer
from app.reranker.reranker import rerank
from app.retrieval.retriever import retrieve_chunks

router = APIRouter(prefix="/query", tags=["Query"])


class QueryRequest(BaseModel):
    query: str


@router.post("/")
def query(request: QueryRequest, db: Session = Depends(get_db)):
    """
    RAG query endpoint.
    Retrieves relevant chunks, reranks them, and generates an answer.
    """
    q = request.query.strip()

    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # ── 1. Check cache ────────────────────────────────────
    cached = get_cached(q)
    if cached:
        return {**cached, "cached": True}

    logger.info(f"Query received: '{q[:80]}'")

    # ── 2. Retrieve top-k chunks via vector search ────────
    chunks = retrieve_chunks(q, db)

    if not chunks:
        return {
            "query": q,
            "answer": "I don't have enough information to answer that.",
            "sources": [],
            "cached": False,
        }

    # ── 3. Rerank chunks ──────────────────────────────────
    ranked_chunks = rerank(q, chunks)

    # ── 4. Generate answer ────────────────────────────────
    answer = generate_answer(q, ranked_chunks)

    # ── 5. Build response ─────────────────────────────────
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

    # ── 6. Cache and return ───────────────────────────────
    set_cache(q, response)
    return response
