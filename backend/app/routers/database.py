"""Database monitoring and historical prediction query endpoints."""
from fastapi import APIRouter
from backend.app.db.db_service import get_db_stats, get_recent_predictions

router = APIRouter(prefix="/api/database", tags=["PostgreSQL Intelligence"])


@router.get("/stats", summary="PostgreSQL Connection & Record Statistics")
def database_stats():
    """Returns database connection status, dialect, and total stored predictions."""
    return get_db_stats()


@router.get("/predictions", summary="Recent Real-Time & Batch Predictions")
def recent_predictions(limit: int = 50):
    """Returns the most recent predictions recorded in PostgreSQL."""
    return get_recent_predictions(limit=limit)
