from sqlalchemy.orm import sessionmaker, Session

from app.db.database import engine

# Create a Session Factory
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


def get_db():
    """
    FastAPI dependency that provides a database session.
    """
    db: Session = SessionLocal()

    try:
        yield db
    finally:
        db.close()