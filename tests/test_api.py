"""Integration tests for FastAPI endpoints."""
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert "version" in data


def test_predict_single_endpoint_valid():
    payload = {
        "customerID": "TEST-API-01",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 6,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 80.50,
        "TotalCharges": 483.00,
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["customerID"] == "TEST-API-01"
    assert "churn_prediction" in data
    assert "churn_probability" in data
    assert "risk_level" in data
    assert "recommended_actions" in data


def test_predict_single_endpoint_invalid_input():
    # Negative MonthlyCharges should fail Pydantic validation
    payload = {
        "customerID": "TEST-FAIL",
        "MonthlyCharges": -50.0,
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 422


def test_predict_batch_endpoint():
    payload = {
        "customers": [
            {
                "customerID": "BATCH-1",
                "Contract": "Two year",
                "tenure": 60,
                "MonthlyCharges": 20.0,
            },
            {
                "customerID": "BATCH-2",
                "Contract": "Month-to-month",
                "tenure": 1,
                "MonthlyCharges": 90.0,
            },
        ]
    }
    res = client.post("/api/predict/batch", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["summary"]["total_records"] == 2
    assert len(data["predictions"]) == 2


def test_analytics_overview_endpoint():
    res = client.get("/api/analytics/overview")
    assert res.status_code == 200
    data = res.json()
    assert data["total_customers"] == 7043
    assert data["churned_customers"] == 1869
    assert data["retained_customers"] == 5174
    assert 26.0 <= data["churn_rate"] <= 27.0


def test_analytics_breakdown_endpoint():
    res = client.get("/api/analytics/breakdown")
    assert res.status_code == 200
    data = res.json()
    assert "contracts" in data
    assert "tenure_cohorts" in data
    assert "service_comparison" in data


def test_model_performance_endpoint():
    res = client.get("/api/model/performance")
    assert res.status_code == 200
    data = res.json()
    assert "confusion_matrix" in data
    assert "roc_curve" in data
    assert "top_features" in data


def test_model_comparison_endpoint():
    res = client.get("/api/model/comparison")
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)
    assert len(data) >= 6


def test_database_stats_endpoint():
    res = client.get("/api/database/stats")
    assert res.status_code == 200
    data = res.json()
    assert "status" in data
    assert "total_logged_predictions" in data


def test_database_predictions_endpoint():
    res = client.get("/api/database/predictions")
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)


def test_frontend_dist_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "RetainIQ" in res.text

