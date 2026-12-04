"""Database package exports."""
from backend.app.db.database import get_db, engine, SessionLocal, DB_DIALECT
from backend.app.db.models import (
    CustomerEntity,
    PredictionRecord,
    BatchPredictionJob,
    ModelMetadataEntity,
)
from backend.app.db.db_service import (
    init_db,
    save_prediction,
    save_batch_job,
    get_recent_predictions,
    get_db_stats,
)

__all__ = [
    "get_db",
    "engine",
    "SessionLocal",
    "DB_DIALECT",
    "CustomerEntity",
    "PredictionRecord",
    "BatchPredictionJob",
    "ModelMetadataEntity",
    "init_db",
    "save_prediction",
    "save_batch_job",
    "get_recent_predictions",
    "get_db_stats",
]
