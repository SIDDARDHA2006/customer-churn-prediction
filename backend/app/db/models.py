"""SQLAlchemy ORM models for RetainIQ customer churn platform."""
from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON
from backend.app.db.database import Base


def utc_now():
    return datetime.now(timezone.utc)


class CustomerEntity(Base):
    """Customer profile record stored in the database."""
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    customer_id = Column(String(64), unique=True, index=True, nullable=False)
    gender = Column(String(16))
    senior_citizen = Column(Integer, default=0)
    partner = Column(String(8))
    dependents = Column(String(8))
    tenure = Column(Integer, default=0)
    phone_service = Column(String(8))
    multiple_lines = Column(String(32))
    internet_service = Column(String(32))
    online_security = Column(String(32))
    online_backup = Column(String(32))
    device_protection = Column(String(32))
    tech_support = Column(String(32))
    streaming_tv = Column(String(32))
    streaming_movies = Column(String(32))
    contract = Column(String(32))
    paperless_billing = Column(String(8))
    payment_method = Column(String(64))
    monthly_charges = Column(Float, default=0.0)
    total_charges = Column(Float, default=0.0)
    created_at = Column(DateTime, default=utc_now)


class PredictionRecord(Base):
    """Log of every single-customer prediction made via the API."""
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    customer_id = Column(String(64), index=True, nullable=False)
    churn_prediction = Column(Integer, nullable=False)  # 0 = Retained, 1 = Churn
    churn_label = Column(String(16), nullable=False)     # "Retained" or "Churn"
    churn_probability = Column(Float, nullable=False)
    retention_probability = Column(Float, nullable=False)
    risk_level = Column(String(16), nullable=False)      # Low, Medium, High, Critical
    confidence_score = Column(Float, default=0.0)
    increasing_factors = Column(JSON, default=list)
    decreasing_factors = Column(JSON, default=list)
    recommended_actions = Column(JSON, default=list)
    created_at = Column(DateTime, default=utc_now, index=True)


class BatchPredictionJob(Base):
    """Record of bulk batch inference runs."""
    __tablename__ = "batch_prediction_jobs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    total_records = Column(Integer, nullable=False)
    predicted_churn_count = Column(Integer, default=0)
    predicted_retained_count = Column(Integer, default=0)
    high_risk_count = Column(Integer, default=0)
    average_churn_probability = Column(Float, default=0.0)
    created_at = Column(DateTime, default=utc_now)


class ModelMetadataEntity(Base):
    """Saved metadata, benchmarks, and model parameters."""
    __tablename__ = "model_metadata_records"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    model_name = Column(String(128), nullable=False)
    algorithm = Column(String(64), nullable=False)
    features_count = Column(Integer, default=54)
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    roc_auc = Column(Float)
    hyperparameters = Column(JSON, default=dict)
    created_at = Column(DateTime, default=utc_now)
