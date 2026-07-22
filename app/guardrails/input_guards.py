import re
import time

import redis

from app.core.config import settings
from app.core.logger import logger
from app.guardrails.exceptions import GuardrailViolation

# ── Constants ─────────────────────────────────────────────────────────────────

MAX_QUERY_LENGTH = 1000  # characters
RATE_LIMIT_REQUESTS = 20  # max requests
RATE_LIMIT_WINDOW = 60   # per N seconds

# ── Prompt Injection Patterns ─────────────────────────────────────────────────

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?",
    r"forget\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?",
    r"you\s+are\s+now\s+",
    r"act\s+as\s+(if\s+you\s+are\s+)?a(n)?\s+",
    r"pretend\s+(you\s+are|to\s+be)\s+",
    r"roleplay\s+as\s+",
    r"your\s+(new\s+)?instructions?\s+(are|is)\s*:",
    r"system\s*prompt\s*:",
    r"<\s*system\s*>",
    r"\[system\]",
    r"do\s+anything\s+now",
    r"jailbreak",
    r"bypass\s+(your\s+)?(safety|restriction|filter|guideline)",
    r"override\s+(your\s+)?(safety|restriction|filter|instruction)",
]

_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# ── PII Patterns ──────────────────────────────────────────────────────────────

_PII_PATTERNS = {
    "email":       r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    "phone":       r"\b(\+?\d[\d\s\-().]{7,}\d)\b",
    "credit_card": r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b",
    "ssn":         r"\b\d{3}-\d{2}-\d{4}\b",
    "ip_address":  r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
}

_PII_RE = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in _PII_PATTERNS.items()}

# ── Redis client (for rate limiting) ─────────────────────────────────────────

_redis: redis.Redis | None = None


def _get_redis() -> redis.Redis:
    global _redis
    if _redis is None:
        _redis = redis.from_url(settings.redis_url, decode_responses=True)
    return _redis


# ── Guards ────────────────────────────────────────────────────────────────────

def check_length(query: str) -> None:
    """Block queries that are too long."""
    if len(query) > MAX_QUERY_LENGTH:
        raise GuardrailViolation(
            "length",
            f"Query too long ({len(query)} chars). Max allowed: {MAX_QUERY_LENGTH}.",
        )


def check_prompt_injection(query: str) -> None:
    """Detect prompt injection and jailbreak attempts."""
    match = _INJECTION_RE.search(query)
    if match:
        logger.warning(f"Prompt injection detected: '{match.group()}'")
        raise GuardrailViolation(
            "prompt_injection",
            "Query contains a prompt injection pattern and cannot be processed.",
        )


def check_pii(query: str) -> None:
    """Detect PII in the query (email, phone, credit card, SSN, IP)."""
    for pii_type, pattern in _PII_RE.items():
        if pattern.search(query):
            logger.warning(f"PII detected in query: {pii_type}")
            raise GuardrailViolation(
                "pii",
                f"Query appears to contain sensitive personal information ({pii_type}). "
                "Please remove PII before querying.",
            )


def check_rate_limit(client_ip: str) -> None:
    """Sliding-window rate limiter using Redis."""
    key = f"rag:rate:{client_ip}"
    r = _get_redis()

    count = r.incr(key)
    if count == 1:
        r.expire(key, RATE_LIMIT_WINDOW)

    if count > RATE_LIMIT_REQUESTS:
        ttl = r.ttl(key)
        logger.warning(f"Rate limit exceeded for IP: {client_ip} ({count} requests)")
        raise GuardrailViolation(
            "rate_limit",
            f"Too many requests. Limit is {RATE_LIMIT_REQUESTS} per {RATE_LIMIT_WINDOW}s. "
            f"Try again in {ttl}s.",
        )


def run_input_guards(query: str, client_ip: str) -> None:
    """Run all input guardrails in order. Raises GuardrailViolation on failure."""
    check_length(query)
    check_prompt_injection(query)
    check_pii(query)
    check_rate_limit(client_ip)
    logger.debug(f"Input guardrails passed for query: '{query[:60]}'")
