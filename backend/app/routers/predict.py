"""Prediction endpoints router for single and batch customer evaluations."""
import logging
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException, status
from backend.app.schemas import (
    CustomerInput,
    BatchCustomerInput,
    SinglePredictionResponse,
    BatchPredictionResponse,
)
from backend.app.services.model_service import ModelService
from backend.app.services.analytics_service import AnalyticsService
from backend.app.db.db_service import (
    DatabasePersistenceError,
    save_prediction,
    save_predictions,
    save_batch_job,
)

router = APIRouter(prefix="/api/predict", tags=["Predictions & Inference"])
logger = logging.getLogger("churn.predict")


@router.post("", response_model=SinglePredictionResponse, summary="Predict Churn for Single Customer")
def predict_single_customer(customer: CustomerInput):
    """Accepts raw customer attributes and returns churn prediction, probability,
    risk categorization, SHAP-derived contributing drivers, and prescriptive retention actions.
    Persists prediction to PostgreSQL.
    """
    try:
        service = ModelService.get_instance()
        resp = service.predict_single(customer)
        save_prediction(resp.customerID, resp.model_dump())
        return resp
    except DatabasePersistenceError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction persistence failed; please retry.",
        ) from e
    except Exception as e:
        logger.exception("Prediction inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction could not be completed.",
        ) from e


@router.post("/batch", response_model=BatchPredictionResponse, summary="Batch Customer Churn Prediction")
def predict_batch_customers(batch_input: BatchCustomerInput):
    """Processes up to 5,000 customer records in vectorized batch mode.
    Returns individual predictions, probability distributions, risk tiers, and aggregate summary.
    Persists batch job summary to PostgreSQL.
    """
    try:
        service = ModelService.get_instance()
        resp = service.predict_batch(batch_input.customers)
        save_batch_job(resp.summary.model_dump())
        save_predictions([(p.customerID, p.model_dump()) for p in resp.predictions])
        return resp
    except DatabasePersistenceError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Batch results could not be fully saved; a batch summary may already be stored.",
        ) from e
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch prediction could not be completed.",
        ) from e


@router.get("/samples", summary="Get Predefined Customer Archetypes")
def get_sample_customers() -> List[Dict[str, Any]]:
    """Returns representative customer profiles (High Risk, Low Risk, Moderate Risk)
    for quick demonstration and testing in the prediction UI.
    """
    return [
        {
            "label": "High-Risk Customer (Month-to-month, Fiber, No Support)",
            "customerID": "DEMO-HIGH-01",
            "gender": "Female",
            "SeniorCitizen": 1,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 2,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 94.85,
            "TotalCharges": 189.70,
        },
        {
            "label": "Low-Risk Customer (2-Year Contract, Loyal, Tech Bundle)",
            "customerID": "DEMO-LOW-02",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 62,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 64.10,
            "TotalCharges": 3974.20,
        },
        {
            "label": "Moderate-Risk Customer (1-Year Contract, Mid Tenure)",
            "customerID": "DEMO-MED-03",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 24,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "One year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 85.50,
            "TotalCharges": 2052.00,
        },
    ]
