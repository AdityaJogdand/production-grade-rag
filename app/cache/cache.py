import hashlib
import json

import redis

from app.core.config import settings
from app.core.logger import logger

_redis: redis.Redis | None = None


def _get_redis() -> redis.Redis:
    global _redis
    if _redis is None:
        _redis = redis.from_url(settings.redis_url, decode_responses=True)
    return _redis


def _make_key(query: str) -> str:
    digest = hashlib.sha256(query.strip().lower().encode()).hexdigest()[:16]
    return f"rag:query:{digest}"


def get_cached(query: str) -> dict | None:
    """Return cached response for a query, or None if not cached."""
    try:
        r = _get_redis()
        value = r.get(_make_key(query))
        if value:
            logger.info(f"Cache HIT for query: '{query[:60]}'")
            return json.loads(value)
    except Exception as e:
        logger.warning(f"Cache get failed: {e}")
    return None


def set_cache(query: str, response: dict) -> None:
    """Cache a query response with TTL from settings."""
    try:
        r = _get_redis()
        r.setex(_make_key(query), settings.cache_ttl, json.dumps(response))
        logger.info(f"Cache SET for query: '{query[:60]}' (ttl={settings.cache_ttl}s)")
    except Exception as e:
        logger.warning(f"Cache set failed: {e}")
