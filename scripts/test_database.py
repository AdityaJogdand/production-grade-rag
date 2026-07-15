import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text

from app.core.config import settings
from app.core.logger import logger
from app.db.database import engine
from app.db.session import SessionLocal


logger.info("========== CONFIG ==========")
logger.info(f"Database URL : {settings.database_url}")
logger.info(f"Redis URL    : {settings.redis_url}")

logger.info("========== ENGINE ==========")
logger.info(f"{engine}")

logger.info("========== CONNECTION TEST ==========")

with engine.connect() as conn:
    version = conn.execute(text("SELECT version();"))
    logger.success(version.scalar())

logger.info("========== SESSION TEST ==========")

db = SessionLocal()

try:
    result = db.execute(text("SELECT current_database();"))
    logger.success(f"Connected to DB: {result.scalar()}")

finally:
    db.close()

logger.success("Everything is working 🎉")