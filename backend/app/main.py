"""FastAPI application entry point."""
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import CORS_ORIGINS, FIGURES_DIR, FRONTEND_DIST_DIR
from backend.app.routers import health, predict, analytics, models, database
from backend.app.services.model_service import ModelService
from backend.app.services.analytics_service import AnalyticsService
from backend.app.db.db_service import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler to pre-warm models and services on startup."""
    logger.info("Initializing Machine Learning Inference, Analytics, and Database Services...")
    try:
        init_db()
        ModelService.get_instance()
        AnalyticsService.get_instance()
        logger.info("All services loaded and ready for traffic.")
    except Exception as e:
        logger.error("Error during startup service initialization: %s", str(e), exc_info=True)
    yield
    logger.info("Application shutting down.")


app = FastAPI(
    title="RetainIQ Customer Churn Prediction API",
    description="Enterprise REST API for customer churn risk scoring, SHAP explainability, and SaaS retention intelligence.",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS configuration - permissive to allow Vite dev server on 5173 / 5174 / 5175
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):(5173|5174|5175|3000|8000|8001)",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error processing %s: %s", request.url.path, str(exc), exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "InternalServerError", "message": "An internal server error occurred."},
    )

# Include Routers
app.include_router(health.router)
app.include_router(predict.router)
app.include_router(analytics.router)
app.include_router(models.router)
app.include_router(database.router)

# API Root Overview
@app.get("/api", summary="API Overview")
def api_root():
    return {
        "service": "RetainIQ Customer Churn Prediction API",
        "version": "2.0.0",
        "status": "online",
        "documentation": "/docs",
        "health": "/api/health",
        "endpoints": {
            "health": "/api/health",
            "predict_single": "/api/predict",
            "predict_batch": "/api/predict/batch",
            "predict_samples": "/api/predict/samples",
            "analytics_overview": "/api/analytics/overview",
            "analytics_breakdown": "/api/analytics/breakdown",
            "model_performance": "/api/model/performance",
            "model_comparison": "/api/model/comparison",
            "model_shap": "/api/model/shap",
            "database_stats": "/api/database/stats",
            "database_predictions": "/api/database/predictions",
        }
    }

# Mount documentation figures for visual artifacts inspection
if FIGURES_DIR.exists():
    app.mount("/static/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

# Mount frontend production build if available
if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {
            "name": "RetainIQ Customer Churn Prediction API",
            "version": "2.0.0",
            "status": "online",
            "documentation": "/docs",
            "health": "/api/health",
        }


if __name__ == "__main__":
    import uvicorn
    from backend.app.config import HOST, PORT
    uvicorn.run("backend.app.main:app", host=HOST, port=PORT, reload=True)
