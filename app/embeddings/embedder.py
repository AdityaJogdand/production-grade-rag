from google import genai
from google.genai import types

from app.core.config import settings
from app.core.logger import logger

# Gemini text-embedding-004 → 768 dimensions
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM = 3072

# Gemini allows up to 100 texts per batch request
BATCH_SIZE = 100

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=settings.google_api_key,
            http_options=types.HttpOptions(api_version="v1"),
        )
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts using Gemini text-embedding-004.
    Automatically batches requests to stay within API limits.
    Returns a list of 768-dimensional float vectors.
    """
    if not texts:
        return []

    client = _get_client()
    all_embeddings: list[list[float]] = []

    for batch_start in range(0, len(texts), BATCH_SIZE):
        batch = texts[batch_start : batch_start + BATCH_SIZE]

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )

        batch_embeddings = [e.values for e in response.embeddings]
        all_embeddings.extend(batch_embeddings)

        logger.debug(
            f"Embedded batch {batch_start // BATCH_SIZE + 1}: "
            f"{len(batch)} texts → {len(batch_embeddings)} vectors"
        )

    logger.info(f"Embedding complete: {len(texts)} texts → {len(all_embeddings)} vectors ({EMBEDDING_DIM}d)")
    return all_embeddings


def embed_query(query: str) -> list[float]:
    """
    Embed a single query string for similarity search.
    Uses RETRIEVAL_QUERY task type (optimised for search queries).
    """
    client = _get_client()

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[query],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )

    embedding = response.embeddings[0].values
    logger.debug(f"Query embedded: {len(embedding)}d vector")
    return embedding
