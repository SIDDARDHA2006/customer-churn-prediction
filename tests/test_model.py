"""Unit tests for model inference, probability bounds, and explainability."""
import pytest
import numpy as np
from backend.app.schemas import CustomerInput
from backend.app.services.model_service import ModelService, get_risk_level


@pytest.fixture(scope="module")
def model_service():
    return ModelService.get_instance()


def test_model_loaded_and_healthy(model_service):
    assert model_service.is_healthy()
    assert len(model_service.feature_names) == 54


def test_single_customer_prediction(model_service):
    cust = CustomerInput(
        customerID="TEST-HIGH-01",
        Contract="Month-to-month",
        tenure=2,
        MonthlyCharges=95.0,
        InternetService="Fiber optic",
        OnlineSecurity="No",
        TechSupport="No",
        PaymentMethod="Electronic check",
    )
    resp = model_service.predict_single(cust)
    assert resp.customerID == "TEST-HIGH-01"
    assert resp.churn_prediction in [0, 1]
    assert 0.0 <= resp.churn_probability <= 1.0
    assert 0.0 <= resp.retention_probability <= 1.0
    assert resp.risk_level in ["Low", "Medium", "High", "Critical"]
    assert len(resp.increasing_risk_factors) > 0 or len(resp.decreasing_risk_factors) > 0
    assert len(resp.recommended_actions) > 0


def test_batch_customer_prediction(model_service):
    customers = [
        CustomerInput(customerID=f"CUST-{i}", tenure=i * 10, MonthlyCharges=30.0 + i * 15)
        for i in range(5)
    ]
    batch_resp = model_service.predict_batch(customers)
    assert batch_resp.summary.total_records == 5
    assert len(batch_resp.predictions) == 5
    assert batch_resp.summary.predicted_churn_count + batch_resp.summary.predicted_retained_count == 5


def test_risk_level_mapping():
    assert get_risk_level(0.10)[0] == "Low"
    assert get_risk_level(0.35)[0] == "Medium"
    assert get_risk_level(0.60)[0] == "High"
    assert get_risk_level(0.85)[0] == "Critical"


def test_inference_on_unseen_raw_records(model_service):
    """Verifies end-to-end inference on completely raw customer dictionaries."""
    from ml.preprocessing.data_prep import load_raw
    raw_df = load_raw()
    # Pick 10 random unseen customer records
    sample_records = raw_df.sample(10, random_state=99).to_dict(orient="records")
    
    customers = [CustomerInput(**rec) for rec in sample_records]
    batch_resp = model_service.predict_batch(customers)
    
    assert len(batch_resp.predictions) == 10
    for pred in batch_resp.predictions:
        assert pred.churn_prediction in (0, 1)
        assert 0.0 <= pred.churn_probability <= 1.0
        assert pred.risk_level in ("Low", "Medium", "High", "Critical")
        assert len(pred.recommended_actions) > 0
