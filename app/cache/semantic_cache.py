import hashlib
import json

import numpy as np
import redis

from app.core.config import settings
from app.core.logger import logger

# Cosine similarity threshold — queries above this are considered "same meaning"
SIMILARITY_THRESHOLD = 0.80

_KEY_PREFIX = "rag:sem:"

_redis: redis.Redis | None = None


def _get_redis() -> redis.Redis:
    global _redis
    if _redis is None:
        _redis = redis.from_url(settings.redis_url, decode_responses=True)
    return _redis


def _make_key(query: str) -> str:
    digest = hashlib.sha256(query.strip().lower().encode()).hexdigest()[:16]
    return f"{_KEY_PREFIX}{digest}"


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def get_semantic_cached(query_embedding: list[float]) -> dict | None:
    """
    Scan all semantic cache entries and return a cached response if any
    stored query embedding has cosine similarity >= SIMILARITY_THRESHOLD.
    Returns None on cache miss or error.
    """
    try:
        r = _get_redis()
        best_sim = 0.0
        best_response: dict | None = None

        for key in r.scan_iter(f"{_KEY_PREFIX}*"):
            raw = r.get(key)
            if not raw:
                continue
            data = json.loads(raw)
            sim = _cosine_similarity(query_embedding, data["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_response = data["response"]

        if best_response is not None and best_sim >= SIMILARITY_THRESHOLD:
            logger.info(f"Semantic cache HIT (similarity={best_sim:.4f})")
            return best_response

    except Exception as e:
        logger.warning(f"Semantic cache get failed: {e}")

    return None


def set_semantic_cache(query: str, query_embedding: list[float], response: dict) -> None:
    """
    Store a query's embedding and response together under a single TTL key.
    Later lookups compare incoming embeddings against this stored one.
    """
    try:
        r = _get_redis()
        key = _make_key(query)
        payload = json.dumps({"query": query, "embedding": query_embedding, "response": response})
        r.setex(key, settings.cache_ttl, payload)
        logger.info(f"Semantic cache SET for query: '{query[:60]}' (ttl={settings.cache_ttl}s)")
    except Exception as e:
        logger.warning(f"Semantic cache set failed: {e}")
