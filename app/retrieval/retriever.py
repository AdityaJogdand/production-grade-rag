from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logger import logger
from app.db.models import Chunk
from app.embeddings.embedder import embed_query


def retrieve_chunks(query: str, db: Session) -> list[dict]:
    """
    Embed the query and retrieve the top-k most similar chunks
    from the database using pgvector cosine distance.
    """
    query_vector = embed_query(query)

    results = (
        db.query(
            Chunk,
            Chunk.embedding.cosine_distance(query_vector).label("distance"),
        )
        .order_by("distance")
        .limit(settings.top_k)
        .all()
    )

    chunks = [
        {
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "score": round(1 - float(distance), 4),  # convert distance → similarity
        }
        for chunk, distance in results
    ]

    logger.info(f"Retrieved {len(chunks)} chunks for query (top_k={settings.top_k})")
    return chunks
