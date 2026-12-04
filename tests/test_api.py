"""Integration tests for FastAPI endpoints."""
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.db.db_service import (
    DatabasePersistenceError,
    init_db,
    save_prediction,
    save_predictions,
)
from backend.app.routers import health as health_router
from backend.app.routers import predict as predict_router
from backend.app.schemas import (
    BatchPredictionResponse,
    BatchPredictionSummary,
    SinglePredictionResponse,
)

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def initialize_test_database():
    init_db()


def _prediction(customer_id):
    return SinglePredictionResponse(
        customerID=customer_id,
        churn_prediction=0,
        churn_label="Retained",
        churn_probability=0.1,
        retention_probability=0.9,
        risk_level="Low",
        risk_color="#10b981",
        increasing_risk_factors=[],
        decreasing_risk_factors=[],
        recommended_actions=[],
        confidence_score=90.0,
    )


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


def test_save_prediction_raises_when_database_write_fails():
    class FailingSession:
        def add(self, record):
            raise RuntimeError("sensitive database detail")

        def rollback(self):
            pass

    with pytest.raises(DatabasePersistenceError, match="Could not persist prediction"):
        save_prediction("TEST-DB-FAIL", {}, db=FailingSession())


def test_save_predictions_commits_the_full_batch_once():
    class RecordingSession:
        def __init__(self):
            self.records = []
            self.commits = 0

        def add_all(self, records):
            self.records.extend(records)

        def commit(self):
            self.commits += 1

        def rollback(self):
            pass

    session = RecordingSession()
    predictions = [(f"BATCH-{index}", {}) for index in range(51)]

    save_predictions(predictions, db=session)

    assert len(session.records) == 51
    assert session.commits == 1


def test_predict_single_returns_service_unavailable_when_persistence_fails(monkeypatch):
    class StubModelService:
        def predict_single(self, customer):
            return _prediction(customer.customerID)

    def fail_persistence(*args):
        raise DatabasePersistenceError("sensitive database detail")

    monkeypatch.setattr(
        predict_router.ModelService,
        "get_instance",
        staticmethod(lambda: StubModelService()),
    )
    monkeypatch.setattr(predict_router, "save_prediction", fail_persistence)

    res = client.post("/api/predict", json={"customerID": "TEST-DB-FAIL"})

    assert res.status_code == 503
    assert res.json()["detail"] == "Prediction persistence failed; please retry."
    assert "sensitive database detail" not in res.text


def test_predict_does_not_expose_inference_exception(monkeypatch):
    class FailingModelService:
        def predict_single(self, customer):
            raise RuntimeError("sensitive inference detail")

    monkeypatch.setattr(
        predict_router.ModelService,
        "get_instance",
        staticmethod(lambda: FailingModelService()),
    )

    res = client.post("/api/predict", json={"customerID": "TEST-ERROR"})

    assert res.status_code == 500
    assert res.json()["detail"] == "Prediction could not be completed."
    assert "sensitive inference detail" not in res.text


def test_global_exception_handler_does_not_expose_exception(monkeypatch):
    def fail_health_check():
        raise RuntimeError("sensitive health detail")

    monkeypatch.setattr(
        health_router.ModelService,
        "get_instance",
        staticmethod(fail_health_check),
    )

    res = TestClient(app, raise_server_exceptions=False).get("/api/health")

    assert res.status_code == 500
    assert res.json()["message"] == "An internal server error occurred."
    assert "sensitive health detail" not in res.text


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


def test_predict_batch_persists_every_result(monkeypatch):
    predictions = [_prediction(f"BATCH-{index}") for index in range(51)]
    batch_result = BatchPredictionResponse(
        summary=BatchPredictionSummary(
            total_records=51,
            predicted_churn_count=0,
            predicted_retained_count=51,
            average_churn_probability=0.1,
            high_risk_count=0,
        ),
        predictions=predictions,
    )

    class StubModelService:
        def predict_batch(self, customers):
            return batch_result

    persisted_customer_ids = []
    monkeypatch.setattr(
        predict_router.ModelService,
        "get_instance",
        staticmethod(lambda: StubModelService()),
    )
    monkeypatch.setattr(predict_router, "save_batch_job", lambda summary: None)
    monkeypatch.setattr(
        predict_router,
        "save_predictions",
        lambda items: persisted_customer_ids.extend(customer_id for customer_id, _ in items),
    )

    res = client.post(
        "/api/predict/batch",
        json={"customers": [{"customerID": f"BATCH-{index}"} for index in range(51)]},
    )

    assert res.status_code == 200
    assert len(res.json()["predictions"]) == 51
    assert len(persisted_customer_ids) == 51


def test_predict_batch_returns_service_unavailable_when_persistence_fails(monkeypatch):
    class StubModelService:
        def predict_batch(self, customers):
            return BatchPredictionResponse(
                summary=BatchPredictionSummary(
                    total_records=1,
                    predicted_churn_count=0,
                    predicted_retained_count=1,
                    average_churn_probability=0.1,
                    high_risk_count=0,
                ),
                predictions=[_prediction("BATCH-FAIL")],
            )

    def fail_persistence(items):
        raise DatabasePersistenceError("sensitive database detail")

    monkeypatch.setattr(
        predict_router.ModelService,
        "get_instance",
        staticmethod(lambda: StubModelService()),
    )
    monkeypatch.setattr(predict_router, "save_batch_job", lambda summary: None)
    monkeypatch.setattr(predict_router, "save_predictions", fail_persistence)

    res = client.post("/api/predict/batch", json={"customers": [{"customerID": "BATCH-FAIL"}]})

    assert res.status_code == 503
    assert "sensitive database detail" not in res.text


def test_cors_allows_local_frontend_origin():
    res = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert res.status_code == 200
    assert res.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_rejects_unconfigured_origin():
    res = client.options(
        "/api/health",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert res.status_code == 400
    assert "access-control-allow-origin" not in res.headers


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

