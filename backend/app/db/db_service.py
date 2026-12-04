"""Database persistence service for RetainIQ."""
import logging
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from backend.app.db.database import Base, engine, SessionLocal, DB_DIALECT
from backend.app.db.models import (
    CustomerEntity,
    PredictionRecord,
    BatchPredictionJob,
    ModelMetadataEntity,
)
from backend.app.config import DATASET_PATH, MODEL_METADATA_PATH
from ml.preprocessing.data_prep import clean
import pandas as pd
import json

logger = logging.getLogger("churn.db_service")


class DatabasePersistenceError(RuntimeError):
    """Raised when prediction data cannot be saved."""


def init_db():
    """Initializes tables and optionally seeds reference customers."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database schema synchronized (Dialect: %s)", DB_DIALECT)

        # Seed metadata if empty
        db = SessionLocal()
        try:
            if db.query(ModelMetadataEntity).count() == 0 and MODEL_METADATA_PATH.exists():
                with open(MODEL_METADATA_PATH) as f:
                    meta = json.load(f)
                test_metrics = meta.get("test_metrics", {})
                db_meta = ModelMetadataEntity(
                    model_name=meta.get("model_name", "Tuned Gradient Boosting"),
                    algorithm=meta.get("algorithm", "GradientBoostingClassifier"),
                    features_count=meta.get("features_count", 54),
                    accuracy=test_metrics.get("accuracy"),
                    precision=test_metrics.get("precision"),
                    recall=test_metrics.get("recall"),
                    f1_score=test_metrics.get("f1"),
                    roc_auc=test_metrics.get("roc_auc"),
                    hyperparameters=meta.get("hyperparameters", {}),
                )
                db.add(db_meta)
                db.commit()
                logger.info("Seeded model metadata into database.")
        finally:
            db.close()
    except Exception as e:
        logger.error("Failed to initialize database tables: %s", str(e), exc_info=True)


def save_prediction(
    customer_id: str,
    prediction_result: Dict[str, Any],
    db: Optional[Session] = None
) -> PredictionRecord:
    """Persists a single prediction record."""
    should_close = False
    if db is None:
        db = SessionLocal()
        should_close = True

    try:
        rec = _make_prediction_record(customer_id, prediction_result)
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return rec
    except Exception as e:
        db.rollback()
        logger.exception("Error saving prediction for %s", customer_id)
        raise DatabasePersistenceError("Could not persist prediction") from e
    finally:
        if should_close:
            db.close()


def save_predictions(
    predictions: List[tuple[str, Dict[str, Any]]],
    db: Optional[Session] = None,
) -> None:
    """Persists a batch of predictions in a single transaction."""
    if not predictions:
        return

    should_close = False
    if db is None:
        db = SessionLocal()
        should_close = True

    try:
        records = [_make_prediction_record(customer_id, result) for customer_id, result in predictions]
        db.add_all(records)
        db.commit()
    except Exception as e:
        db.rollback()
        logger.exception("Error saving batch of %d predictions", len(predictions))
        raise DatabasePersistenceError("Could not persist batch predictions") from e
    finally:
        if should_close:
            db.close()


def _make_prediction_record(customer_id: str, prediction_result: Dict[str, Any]) -> PredictionRecord:
    inc_factors = [
        f.model_dump() if hasattr(f, "model_dump") else (f if isinstance(f, dict) else dict(f))
        for f in prediction_result.get("increasing_risk_factors", [])
    ]
    dec_factors = [
        f.model_dump() if hasattr(f, "model_dump") else (f if isinstance(f, dict) else dict(f))
        for f in prediction_result.get("decreasing_risk_factors", [])
    ]
    return PredictionRecord(
        customer_id=customer_id,
        churn_prediction=prediction_result.get("churn_prediction", 0),
        churn_label=prediction_result.get("churn_label", "Retained"),
        churn_probability=prediction_result.get("churn_probability", 0.0),
        retention_probability=prediction_result.get("retention_probability", 1.0),
        risk_level=prediction_result.get("risk_level", "Low"),
        confidence_score=prediction_result.get("confidence_score", 0.0),
        increasing_factors=inc_factors,
        decreasing_factors=dec_factors,
        recommended_actions=prediction_result.get("recommended_actions", []),
    )


def save_batch_job(
    batch_summary: Dict[str, Any],
    db: Optional[Session] = None
) -> BatchPredictionJob:
    """Persists batch job summary into the database."""
    should_close = False
    if db is None:
        db = SessionLocal()
        should_close = True

    try:
        job = BatchPredictionJob(
            total_records=batch_summary.get("total_records", 0),
            predicted_churn_count=batch_summary.get("predicted_churn_count", 0),
            predicted_retained_count=batch_summary.get("predicted_retained_count", 0),
            high_risk_count=batch_summary.get("high_risk_count", 0),
            average_churn_probability=batch_summary.get("average_churn_probability", 0.0),
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        return job
    except Exception as e:
        db.rollback()
        logger.exception("Error saving batch prediction job")
        raise DatabasePersistenceError("Could not persist batch job") from e
    finally:
        if should_close:
            db.close()


def get_recent_predictions(limit: int = 50, db: Optional[Session] = None) -> List[Dict[str, Any]]:
    """Retrieves the most recent customer predictions from the database."""
    should_close = False
    if db is None:
        db = SessionLocal()
        should_close = True

    try:
        records = (
            db.query(PredictionRecord)
            .order_by(PredictionRecord.created_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "customer_id": r.customer_id,
                "churn_prediction": r.churn_prediction,
                "churn_label": r.churn_label,
                "churn_probability": round(r.churn_probability, 4),
                "risk_level": r.risk_level,
                "confidence_score": r.confidence_score,
                "top_driver": r.increasing_factors[0].get("label") if r.increasing_factors else "Tenure Anchor",
                "recommended_action": r.recommended_actions[0] if r.recommended_actions else "Standard Care",
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in records
        ]
    except Exception as e:
        logger.error("Error fetching recent predictions: %s", str(e))
        return []
    finally:
        if should_close:
            db.close()


def get_db_stats(db: Optional[Session] = None) -> Dict[str, Any]:
    """Returns database status and activity metrics."""
    should_close = False
    if db is None:
        db = SessionLocal()
        should_close = True

    try:
        pred_count = db.query(PredictionRecord).count()
        batch_count = db.query(BatchPredictionJob).count()
        return {
            "status": "connected",
            "dialect": DB_DIALECT,
            "total_logged_predictions": pred_count,
            "total_batch_jobs": batch_count,
        }
    except Exception as e:
        return {
            "status": "error",
            "dialect": DB_DIALECT,
            "error": str(e),
            "total_logged_predictions": 0,
            "total_batch_jobs": 0,
        }
    finally:
        if should_close:
            db.close()
