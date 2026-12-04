"""Backend configuration and paths."""
import os
from pathlib import Path

# Paths
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SAVED_MODELS_DIR = PROJECT_ROOT / "ml" / "saved_models"
FIGURES_DIR = PROJECT_ROOT / "documentation" / "figures"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

BEST_MODEL_PATH = SAVED_MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = SAVED_MODELS_DIR / "preprocessor.joblib"
FEATURE_PIPELINE_PATH = SAVED_MODELS_DIR / "feature_pipeline.joblib"
FEATURE_NAMES_PATH = SAVED_MODELS_DIR / "feature_names.json"
MODEL_METADATA_PATH = SAVED_MODELS_DIR / "model_metadata.json"
MODELS_COMPARISON_PATH = SAVED_MODELS_DIR / "models_comparison.json"
EVALUATION_METRICS_PATH = SAVED_MODELS_DIR / "evaluation_metrics.json"
SHAP_GLOBAL_PATH = SAVED_MODELS_DIR / "shap_global.json"

# Server settings - default to 8001 as specified by the platform
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8001"))
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

_DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:5175",
    "http://127.0.0.1:5175",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:8001",
    "http://127.0.0.1:8001",
]
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", ",".join(_DEFAULT_CORS_ORIGINS)).split(",")
    if origin.strip()
]
if "*" in CORS_ORIGINS:
    raise ValueError("CORS_ORIGINS must contain explicit origins, not '*'.")
