from contextlib import asynccontextmanager

import redis as redis_client
from fastapi import FastAPI
from sqlalchemy import text

from app.api.routes import documents, query
from app.core.config import settings
from app.core.logger import logger
from app.db.database import engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──────────────────────────────────────────
    logger.info(f"Starting {settings.app_name} [{settings.app_env}]")

    # Verify Postgres
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Postgres connection OK")
    except Exception as e:
        logger.error(f"Postgres connection FAILED: {e}")
        raise

    # Verify Redis
    try:
        r = redis_client.from_url(settings.redis_url)
        r.ping()
        r.close()
        logger.info("Redis connection OK")
    except Exception as e:
        logger.error(f"Redis connection FAILED: {e}")
        raise

    yield

    # ── Shutdown ─────────────────────────────────────────
    logger.info("Shutting down...")
    engine.dispose()
    logger.info("Database connections closed")


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Production-grade RAG system",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


app.include_router(documents.router)
app.include_router(query.router)


@app.get("/health", tags=["Health"])
def health_check():
    """Check Postgres and Redis connectivity."""
    errors = {}

    # Postgres
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        pg_status = "ok"
    except Exception as e:
        pg_status = "error"
        errors["postgres"] = str(e)

    # Redis
    try:
        r = redis_client.from_url(settings.redis_url)
        r.ping()
        r.close()
        redis_status = "ok"
    except Exception as e:
        redis_status = "error"
        errors["redis"] = str(e)

    healthy = not errors

    return {
        "status": "healthy" if healthy else "unhealthy",
        "services": {
            "postgres": pg_status,
            "redis": redis_status,
        },
        **({"errors": errors} if errors else {}),
    }
