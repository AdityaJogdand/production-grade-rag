from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logger import logger
from app.db.models import Chunk
from app.embeddings.embedder import embed_query

# RRF constant — 60 is the standard value from the original paper
RRF_K = 60

# Fetch more candidates from each search before fusing
CANDIDATE_MULTIPLIER = 3


def _vector_search(query_vector: list[float], limit: int, db: Session) -> list[tuple[Chunk, int]]:
    """Return (chunk, rank) pairs ordered by cosine similarity."""
    results = (
        db.query(Chunk)
        .filter(Chunk.embedding.isnot(None))
        .order_by(Chunk.embedding.cosine_distance(query_vector))
        .limit(limit)
        .all()
    )
    return [(chunk, rank + 1) for rank, chunk in enumerate(results)]


def _keyword_search(query: str, limit: int, db: Session) -> list[tuple[Chunk, int]]:
    """Return (chunk, rank) pairs ordered by PostgreSQL full-text rank."""
    ts_query = func.plainto_tsquery("english", query)

    results = (
        db.query(Chunk)
        .filter(Chunk.content_tsv.isnot(None))
        .filter(Chunk.content_tsv.op("@@")(ts_query))
        .order_by(func.ts_rank(Chunk.content_tsv, ts_query).desc())
        .limit(limit)
        .all()
    )
    return [(chunk, rank + 1) for rank, chunk in enumerate(results)]


def _reciprocal_rank_fusion(
    vector_results: list[tuple[Chunk, int]],
    keyword_results: list[tuple[Chunk, int]],
) -> list[dict]:
    """
    Combine vector and keyword results using Reciprocal Rank Fusion.
    RRF score = 1/(k + rank_vector) + 1/(k + rank_keyword)
    Higher score = better combined result.
    """
    scores: dict[int, dict] = {}

    for chunk, rank in vector_results:
        scores[chunk.id] = {
            "chunk": chunk,
            "rrf_score": 0.0,
            "vector_rank": rank,
            "keyword_rank": None,
        }
        scores[chunk.id]["rrf_score"] += 1.0 / (RRF_K + rank)

    for chunk, rank in keyword_results:
        if chunk.id not in scores:
            scores[chunk.id] = {
                "chunk": chunk,
                "rrf_score": 0.0,
                "vector_rank": None,
                "keyword_rank": rank,
            }
        else:
            scores[chunk.id]["keyword_rank"] = rank
        scores[chunk.id]["rrf_score"] += 1.0 / (RRF_K + rank)

    # Sort by RRF score descending
    ranked = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)
    return ranked


def retrieve_chunks(query: str, db: Session, query_vector: list[float] | None = None) -> list[dict]:
    """
    Hybrid retrieval: combines pgvector semantic search with PostgreSQL
    full-text keyword search using Reciprocal Rank Fusion (RRF).

    query_vector: pre-computed query embedding; if None it will be computed here.
    """
    candidate_limit = settings.top_k * CANDIDATE_MULTIPLIER

    # ── 1. Vector search (semantic) ───────────────────────
    if query_vector is None:
        query_vector = embed_query(query)
    vector_results = _vector_search(query_vector, candidate_limit, db)
    logger.info(f"Vector search: {len(vector_results)} candidates")

    # ── 2. Keyword search (BM25-style full-text) ──────────
    keyword_results = _keyword_search(query, candidate_limit, db)
    logger.info(f"Keyword search: {len(keyword_results)} candidates")

    # ── 3. Fuse with RRF ──────────────────────────────────
    fused = _reciprocal_rank_fusion(vector_results, keyword_results)
    top = fused[: settings.top_k]

    chunks = [
        {
            "chunk_id": r["chunk"].id,
            "document_id": r["chunk"].document_id,
            "chunk_index": r["chunk"].chunk_index,
            "content": r["chunk"].content,
            "score": round(r["rrf_score"], 6),
            "vector_rank": r["vector_rank"],
            "keyword_rank": r["keyword_rank"],
        }
        for r in top
    ]

    logger.info(
        f"Hybrid retrieval: {len(vector_results)} vector + "
        f"{len(keyword_results)} keyword → {len(chunks)} fused (top_k={settings.top_k})"
    )
    return chunks
