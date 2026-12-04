"""SQLAlchemy database engine and session configuration."""
import os
import logging
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

logger = logging.getLogger("churn.db")

# Default PostgreSQL connection URI for local environment
DEFAULT_PG_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://siddardha@localhost:5432/churn_db"
)

# SQLite fallback URL for testing or if PostgreSQL is unreachable
SQLITE_FALLBACK_URL = "sqlite:///./churn_storage.db"

def get_engine_and_session():
    """Initializes database engine with PostgreSQL priority and SQLite fallback."""
    try:
        engine = create_engine(
            DEFAULT_PG_URL,
            pool_pre_ping=True,
            pool_recycle=3600,
            echo=False,
        )
        # Test connection
        with engine.connect() as conn:
            pass
        logger.info("Connected successfully to PostgreSQL at %s", DEFAULT_PG_URL.split("@")[-1])
        return engine, sessionmaker(autocommit=False, autoflush=False, bind=engine), "postgresql"
    except Exception as e:
        logger.warning(
            "Could not connect to PostgreSQL (%s). Falling back to SQLite local storage: %s",
            str(e),
            SQLITE_FALLBACK_URL
        )
        fallback_engine = create_engine(
            SQLITE_FALLBACK_URL,
            connect_args={"check_same_thread": False},
            echo=False,
        )
        return fallback_engine, sessionmaker(autocommit=False, autoflush=False, bind=fallback_engine), "sqlite"


engine, SessionLocal, DB_DIALECT = get_engine_and_session()
Base = declarative_base()


def get_db():
    """FastAPI dependency for obtaining a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
