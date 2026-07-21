from sentence_transformers import CrossEncoder

from app.core.logger import logger

_reranker: CrossEncoder | None = None


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        logger.info("Loading reranker model: Qwen/Qwen3-Reranker-0.6B")
        _reranker = CrossEncoder("Qwen/Qwen3-Reranker-0.6B")
        logger.info("Reranker model loaded")
    return _reranker


def rerank(query: str, chunks: list[dict]) -> list[dict]:
    """
    Rerank retrieved chunks using Qwen3 CrossEncoder.
    Returns chunks sorted by reranker score (highest first).
    """
    if not chunks:
        return []

    reranker = _get_reranker()

    pairs = [(query, chunk["content"]) for chunk in chunks]
    scores = reranker.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = round(float(score), 4)

    reranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)

    logger.info(f"Reranked {len(reranked)} chunks — top score: {reranked[0]['rerank_score']}")
    return reranked
