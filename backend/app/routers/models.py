"""Model performance, evaluation benchmarks, and explainability endpoints."""
import json
from fastapi import APIRouter, HTTPException
from backend.app.config import (
    EVALUATION_METRICS_PATH,
    MODELS_COMPARISON_PATH,
    SHAP_GLOBAL_PATH,
    MODEL_METADATA_PATH,
)

router = APIRouter(tags=["Model Intelligence & Evaluation"])


@router.get("/api/model/performance", summary="Detailed Best Model Performance Metrics")
@router.get("/api/models/performance", summary="Detailed Best Model Performance Metrics (Alias)")
def get_model_performance():
    """Returns the confusion matrix, classification report, ROC curve points,
    and Precision-Recall curve points for the deployed model.
    """
    if not EVALUATION_METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Evaluation metrics file not found.")

    with open(EVALUATION_METRICS_PATH) as f:
        return json.load(f)


@router.get("/api/model/comparison", summary="Cross-Model Benchmarking Table")
@router.get("/api/models/comparison", summary="Cross-Model Benchmarking Table (Alias)")
def get_models_comparison():
    """Returns comparative metrics across all 6 evaluated models and tuned model
    including Accuracy, F1-Score, ROC-AUC, 5-Fold Cross-Validation, and training times.
    """
    if not MODELS_COMPARISON_PATH.exists():
        raise HTTPException(status_code=404, detail="Model comparison data not found.")

    with open(MODELS_COMPARISON_PATH) as f:
        return json.load(f)


@router.get("/api/model/shap", summary="Global SHAP Importance Rankings")
@router.get("/api/models/shap", summary="Global SHAP Importance Rankings (Alias)")
def get_shap_global():
    """Returns global feature impact rankings derived from SHAP tree explainers."""
    if not SHAP_GLOBAL_PATH.exists():
        raise HTTPException(status_code=404, detail="Global SHAP data not found.")

    with open(SHAP_GLOBAL_PATH) as f:
        return json.load(f)


@router.get("/api/model/metadata", summary="Model Metadata and Hyperparameters")
@router.get("/api/models/metadata", summary="Model Metadata and Hyperparameters (Alias)")
def get_model_metadata():
    """Returns algorithm type, hyperparameters, training dates, and feature dimensions."""
    if not MODEL_METADATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Model metadata not found.")

    with open(MODEL_METADATA_PATH) as f:
        return json.load(f)
