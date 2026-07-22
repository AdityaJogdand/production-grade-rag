from langfuse import Langfuse

from app.core.config import settings
from app.core.logger import logger

_langfuse: Langfuse | None = None


def get_langfuse() -> Langfuse | None:
    """
    Returns the Langfuse client if keys are configured, otherwise None.
    Tracing is fully optional — the app works fine without it.
    """
    global _langfuse

    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None

    if _langfuse is None:
        _langfuse = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        logger.info(f"Langfuse tracing enabled → {settings.langfuse_host}")

    return _langfuse
