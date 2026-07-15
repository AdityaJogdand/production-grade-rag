from sqlalchemy import create_engine

from app.core.config import settings
from app.core.logger import logger

# Create SQLAlchemy Engine
engine = create_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
)

logger.info("SQLAlchemy Engine initialized")