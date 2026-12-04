"""Health check endpoint router."""
from datetime import datetime, timezone
from fastapi import APIRouter
from backend.app.schemas import HealthResponse
from backend.app.services.model_service import ModelService

router = APIRouter(prefix="/api", tags=["System Health"])


@router.get("/health", response_model=HealthResponse, summary="Service and Model Health Status")
def check_health():
    """Returns the operational status of the API and loaded machine learning models."""
    ms = ModelService.get_instance()
    is_ok = ms.is_healthy()
    meta = ms.metadata

    return HealthResponse(
        status="healthy" if is_ok else "degraded",
        service="Customer Churn Prediction API",
        version="2.0.0",
        model_loaded=is_ok,
        model_name=meta.get("model_name", "GradientBoostingClassifier"),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
