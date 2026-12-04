"""Pydantic schemas for request validation and structured API responses."""
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    """Raw customer attributes matching the Telco churn dataset schema."""
    customerID: Optional[str] = Field(default="CUST-NEW", description="Unique customer identifier")
    gender: Literal["Male", "Female"] = Field(default="Female", description="Customer gender")
    SeniorCitizen: int = Field(default=0, ge=0, le=1, description="Whether customer is a senior citizen (1 or 0)")
    Partner: Literal["Yes", "No"] = Field(default="No", description="Whether customer has a partner")
    Dependents: Literal["Yes", "No"] = Field(default="No", description="Whether customer has dependents")
    tenure: int = Field(default=12, ge=0, le=100, description="Months customer has stayed with the company")
    PhoneService: Literal["Yes", "No"] = Field(default="Yes", description="Whether customer has phone service")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(default="No", description="Multiple phone lines")
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(default="Fiber optic", description="Internet provider")
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(default="No", description="Online security add-on")
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(default="No", description="Online backup add-on")
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(default="No", description="Device protection add-on")
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(default="No", description="Tech support add-on")
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(default="No", description="Streaming TV add-on")
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(default="No", description="Streaming Movies add-on")
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(default="Month-to-month", description="Contract term")
    PaperlessBilling: Literal["Yes", "No"] = Field(default="Yes", description="Whether paperless billing is enabled")
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ] = Field(default="Electronic check", description="Payment method")
    MonthlyCharges: float = Field(default=70.35, ge=0.0, description="Monthly amount charged to the customer")
    TotalCharges: Optional[float] = Field(default=None, ge=0.0, description="Total amount charged; auto-estimated if omitted")


class BatchCustomerInput(BaseModel):
    customers: List[CustomerInput] = Field(..., min_length=1, max_length=5000)


class ContributingFactor(BaseModel):
    feature: str
    label: str
    shap_value: float
    impact: str
    abs_impact: float


class SinglePredictionResponse(BaseModel):
    customerID: str
    churn_prediction: int = Field(description="1 = Churn, 0 = Retained")
    churn_label: str = Field(description="'Churn' or 'Retained'")
    churn_probability: float = Field(description="Predicted probability of churn between 0.0 and 1.0")
    retention_probability: float = Field(description="Predicted probability of retention")
    risk_level: Literal["Low", "Medium", "High", "Critical"]
    risk_color: str
    increasing_risk_factors: List[ContributingFactor]
    decreasing_risk_factors: List[ContributingFactor]
    recommended_actions: List[str]
    confidence_score: float


class BatchPredictionSummary(BaseModel):
    total_records: int
    predicted_churn_count: int
    predicted_retained_count: int
    average_churn_probability: float
    high_risk_count: int


class BatchPredictionResponse(BaseModel):
    summary: BatchPredictionSummary
    predictions: List[SinglePredictionResponse]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    model_loaded: bool
    model_name: Optional[str]
    timestamp: str


class ModelMetricDetail(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    train_time_sec: float
    cv_f1_mean: Optional[float] = None
    cv_f1_std: Optional[float] = None
    cv_roc_auc_mean: Optional[float] = None
    cv_roc_auc_std: Optional[float] = None


class ModelComparisonItem(BaseModel):
    model: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    cv_f1_mean: Optional[float] = None
    cv_f1_std: Optional[float] = None
    cv_roc_auc_mean: Optional[float] = None
    cv_roc_auc_std: Optional[float] = None
    train_time_sec: float


class DashboardOverviewResponse(BaseModel):
    total_customers: int
    churned_customers: int
    retained_customers: int
    churn_rate: float
    retention_rate: float
    average_monthly_charges: float
    average_tenure_months: float
    total_revenue: float
    contract_distribution: Dict[str, Dict[str, Any]]
    tenure_cohorts: Dict[str, Dict[str, Any]]
    internet_services: Dict[str, Dict[str, Any]]
    payment_methods: Dict[str, Dict[str, Any]]
    senior_citizen_breakdown: Dict[str, Dict[str, Any]]
