# RetainIQ: Enterprise Customer Churn Prediction & Retention Intelligence Platform

[![Python 3.14](https://img.shields.io/badge/Python-3.14.8-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19.0-61dafb.svg)](https://react.dev/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6.1-F7931E.svg)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-0.46+-ff69b4.svg)](https://shap.readthedocs.io/)
[![Tailwind CSS 4](https://img.shields.io/badge/TailwindCSS-4.0-38bdf8.svg)](https://tailwindcss.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-336791.svg)](https://www.postgresql.org/)
[![Tests Passing](https://img.shields.io/badge/Tests-20%2F20%20Passing-brightgreen.svg)](tests/)

RetainIQ is an enterprise-grade Customer Churn Prediction and Retention Analytics platform. It translates machine learning classifications into actionable business interventions using game-theoretic SHAP (SHapley Additive exPlanations), individualized retention playbooks, and localized Indian currency financial metrics.

---

## 1. Executive Summary

Customer churn is one of the most critical metrics for subscription and telecommunications businesses. Acquiring new customers costs 5x to 25x more than retaining existing accounts. RetainIQ provides:
- **Predictive Scoring**: Detects churn risk with **80.70% Accuracy**, **84.67% ROC-AUC**, and **59.28% F1-Score**.
- **Transparent Explainability**: Decomposes algorithmic decisions via **SHAP TreeExplainer** into intuitive, client-facing risk factors and protective anchors.
- **Actionable Retention Playbooks**: Maps active risk vectors (e.g., month-to-month contracts, high fiber charges, missing tech support) directly to business mitigation workflows.
- **Indian Financial Localization**: Native formatting with standard Indian numbering (`₹1.61 Cr`, `₹25 Lakh`, `₹75,000`) and Indian comma grouping (`en-IN`).
- **Unified Full-Stack SaaS Experience**: Includes a real-time reactive React dashboard, portfolio-level batch scoring, model benchmarking, and an asynchronous FastAPI backend backed by PostgreSQL.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Client["Presentation Tier (React 19 + Vite + Tailwind CSS - Port 5173)"]
        Dashboard["Executive Analytics Dashboard"]
        Predictor["Real-Time Single Prediction & SHAP Engine"]
        Batch["Portfolio Batch Scoring & CSV Export"]
        Benchmark["Model Performance & ROC / Confusion Matrix"]
        ShapView["Global Feature Explainability (Beeswarm)"]
        Settings["System Settings & Regional Configuration"]
    end

    subgraph API["Application & Inference Tier (FastAPI + Uvicorn - Port 8001)"]
        HealthEndpoint["/api/health"]
        PredictEndpoint["/api/predict & /api/predict/batch"]
        AnalyticsEndpoint["/api/analytics/overview & /breakdown"]
        ModelEndpoint["/api/model/performance & /comparison & /shap"]
        DatabaseEndpoint["/api/database/stats & /predictions"]
        StaticServe["SPA Static Asset Server (frontend/dist)"]
    end

    subgraph DB["Database Tier (PostgreSQL: churn_db)"]
        PredictionHistory[("prediction_history")]
        BatchJobs[("batch_prediction_jobs")]
        ModelMetadata[("model_metadata_records")]
    end

    subgraph ML["Machine Learning Pipeline Tier"]
        RawData[("Telco Dataset (7,043 Records)")]
        Cleaning["Deterministic Cleaning & Null Imputation"]
        FE["Domain Feature Engineering (TenureGroup, ChargeBand, TotalServices)"]
        Preproc["ColumnTransformer (StandardScaler + OneHotEncoder)"]
        TunedModel["Champion Gradient Boosting (150 Estimators, lr=0.05)"]
        ShapEngine["TreeExplainer SHAP Attribution Engine"]
    end

    RawData --> Cleaning --> FE --> Preproc --> TunedModel
    TunedModel --> ShapEngine
    Preproc --> PredictEndpoint
    TunedModel --> PredictEndpoint
    ShapEngine --> PredictEndpoint
    PredictEndpoint --> Client
    PredictEndpoint --> PredictionHistory
    PredictEndpoint --> BatchJobs
    AnalyticsEndpoint --> Dashboard
    DatabaseEndpoint --> Dashboard
    ModelEndpoint --> Benchmark
    StaticServe --> Client
```

---

## 3. Dataset Description

The system trains and benchmarks on the standardized **Telco Customer Churn** dataset (`dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv`):
- **Total Records**: 7,043 customers
- **Original Attributes**: 21 columns (demographics, services, account details, charges, churn label)
- **Target Variable**: `Churn` (1 = Yes, 0 = No)
- **Class Balance**: 5,174 Retained (73.46%) vs. 1,869 Churned (26.54%)
- **Data Partitions**: Stratified 80/20 split (5,634 Training records, 1,409 Test records)
- **Engineered Dimensions**: 54 processed features after domain feature creation and one-hot encoding

---

## 4. Machine Learning Pipeline & Methodology

### 4.1 Data Cleaning & Preprocessing
1. **Whitespace Trimming**: Strips stray whitespace from all categorical text columns.
2. **Deterministic Imputation**: 11 new customers with `tenure == 0` have empty `TotalCharges`. These are imputed deterministically to `0.00`, avoiding data leakage.
3. **Domain Feature Engineering**:
   - `TenureGroup`: Bins continuous customer tenure into 4 distinct loyalty phases (`0-12 Mo`, `13-24 Mo`, `25-48 Mo`, `49-72 Mo`).
   - `ChargeBand`: Categorizes monthly spend into 4 tiers (`Low`, `Medium`, `High`, `Very High`).
   - `TotalServices`: Sum of active digital services (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`).
4. **ColumnTransformer Pipeline**:
   - `StandardScaler`: Applied to continuous features (`tenure`, `MonthlyCharges`, `TotalCharges`, `TotalServices`, `SeniorCitizen`).
   - `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`: Applied to all categorical features, yielding 54 model-ready dimensions.

### 4.2 Class Imbalance Handling
- Applied **SMOTE (Synthetic Minority Over-sampling Technique)** strictly on training partitions after stratified splitting. The test set remains completely unaugmented to prevent data leakage.

### 4.3 Model Training & 5-Fold Stratified Cross-Validation
Six distinct classification architectures were systematically trained and benchmarked:
1. **Gradient Boosting Classifier (Champion)**
2. **Logistic Regression** (L2 Regularized)
3. **Support Vector Machine (SVM)** (RBF Kernel)
4. **Random Forest Classifier**
5. **K-Nearest Neighbors (KNN)**
6. **Decision Tree Classifier**

### 4.4 Hyperparameter Tuning
Hyperparameter optimization was conducted via `GridSearchCV` on Gradient Boosting using 5-fold stratified cross-validation over 80 candidate fits:
- **Best Parameters**: `{'learning_rate': 0.05, 'max_depth': 3, 'min_samples_split': 4, 'n_estimators': 150, 'subsample': 0.8}`
- **Best Cross-Validation ROC-AUC**: `0.8501`

---

## 5. Model Comparison & Empirical Evaluation

All models were evaluated on the held-out test cohort of 1,409 customer records:

| Model Architecture | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | 5-Fold CV F1 (Mean ± Std) | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Tuned)** 🏆 | **80.70%** | **67.35%** | **52.94%** | **59.28%** | **84.67%** | **59.28% ± 2.54%** | 0.82s |
| **Gradient Boosting (Baseline)** | 80.55% | 66.89% | 52.94% | 59.10% | 84.35% | 59.28% ± 2.54% | 0.54s |
| **Logistic Regression** | 79.77% | 64.78% | 52.14% | 57.78% | 84.22% | 59.77% ± 2.36% | 0.01s |
| **SVM (RBF Kernel)** | 79.13% | 65.15% | 45.99% | 53.92% | 79.32% | 56.03% | 1.43s |
| **Random Forest** | 77.86% | 60.40% | 48.13% | 53.57% | 81.94% | 53.62% ± 1.77% | 0.21s |
| **K-Nearest Neighbors (KNN)** | 75.37% | 53.62% | 53.48% | 53.55% | 77.97% | 54.98% ± 0.88% | 0.00s |
| **Decision Tree** | 72.04% | 47.40% | 48.66% | 48.02% | 64.55% | 48.78% ± 1.47% | 0.02s |

### Champion Confusion Matrix (Test Set: 1,409 Customers)
- **True Negatives (TN)**: 939 customers correctly identified as retained (66.6%)
- **False Positives (FP)**: 96 customers flagged as churn risk who remained (6.8%)
- **False Negatives (FN)**: 176 customers who churned without detection (12.5%)
- **True Positives (TP)**: 198 customers correctly captured before churn (14.1%)
- **Specificity (True Negative Rate)**: `90.72%`
- **Sensitivity (True Positive Rate / Recall)**: `52.94%`
- **Precision (Positive Predictive Value)**: `67.35%`

---

## 6. Model Explainability (SHAP Intelligence)

RetainIQ uses `shap.TreeExplainer` to decompose prediction logits into exact Shapley attribution values:
- **Top Risk Drivers (Increasing Churn)**:
  1. `Contract (Month-to-month)`: Strongest positive driver of churn (+0.665 SHAP). Month-to-month accounts exhibit 42.7% churn vs. 2.8% for two-year contracts.
  2. `Internet Service (Fiber optic)`: Accounts on unbundled Fiber Optic experience higher price sensitivity.
  3. `Payment Method (Electronic check)`: High friction payment mechanism with higher churn rate (45.3%).
  4. `Tech Support (No)`: Absence of proactive technical resolution significantly increases churn propensity.
- **Top Protective Drivers (Decreasing Churn)**:
  1. `Customer Tenure`: Top protective feature (-0.978 SHAP). Churn drops from 47.7% in months 0-12 to 6.6% in months 49-72.
  2. `Total Active Services`: High product adoption and multi-service engagement creates high retention stickiness.
  3. `Two-Year Contract`: Substantially locks in retention.
- **Local Customer Attribution**: Every prediction produces individual top 5 risk factors, top 5 protective factors, and tailored retention playbooks.

---

## 7. Machine Learning Notebook Suite

The project includes 7 sequentially structured Jupyter notebooks inside `ml/notebooks/`:

| Notebook | Purpose & Key Outputs |
| :--- | :--- |
| `01_project_setup_and_data_check.ipynb` | Environment verification, dataset schema inspection, data shape `(7043, 21)`, null checks. |
| `02_preprocessing.ipynb` | Deterministic cleaning, whitespace stripping, `TotalCharges` deterministic imputation. |
| `03_eda.ipynb` | Univariate and bivariate distributions, correlation heatmaps, Chi-square tests, and IQR outlier detection. |
| `04_feature_engineering.ipynb` | Creation of `TenureGroup`, `ChargeBand`, `TotalServices`, and ColumnTransformer pipeline producing 54 features. |
| `05_imbalance_and_hyperparameter_tuning.ipynb` | Class imbalance analysis, SMOTE on training split only, 5-fold Stratified GridSearchCV on Gradient Boosting. |
| `06_final_model_training_and_evaluation.ipynb` | Benchmarking 6 models, confusion matrices, ROC/PR curves, and serializing model artifacts to `ml/saved_models/`. |
| `07_shap_explainability.ipynb` | SHAP TreeExplainer computation, global summary/importance plots, single-customer attribution, and prescriptive playbooks. |

---

## 8. Technology Stack

- **Machine Learning**: Python 3.14, Scikit-Learn 1.6.1, NumPy 2.2.3, Pandas 2.2.3, SciPy 1.15.2, Joblib 1.4.2
- **Explainable AI (XAI)**: SHAP 0.46.0 (TreeExplainer)
- **Backend Framework**: FastAPI 0.115.8, Uvicorn 0.34.0, Pydantic 2.10.6, SQLAlchemy 2.0.38, Psycopg2-binary
- **Database**: PostgreSQL 17 (Database: `churn_db` on port 5432)
- **Frontend Dashboard**: React 19, Vite 6, Tailwind CSS 4, Recharts 2.15, Lucide React Icons, Axios
- **Testing & QA**: Pytest 9.2.0, HTTPX 0.28.1

---

## 9. Backend REST API Documentation

The backend service runs on port **8001** and exposes standard REST endpoints:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health status, active model load check, version info |
| `POST` | `/api/predict` | Single-customer churn score, risk tier, SHAP drivers & retention actions (persisted to PostgreSQL) |
| `POST` | `/api/predict/batch` | Vectorized batch scoring for uploaded CSV cohorts (persisted to PostgreSQL) |
| `GET` | `/api/predict/samples` | Curated customer archetypes (High Risk, Low Risk, Moderate Risk) |
| `GET` | `/api/analytics/overview` | Executive KPI cards (Portfolio revenue in ₹ Cr, Total customers, Churn rate) |
| `GET` | `/api/analytics/breakdown` | Cohort aggregations (Contracts, Tenure groups, Internet services) |
| `GET` | `/api/model/performance` | Detailed confusion matrix, classification report, downsampled ROC/PR curves |
| `GET` | `/api/model/comparison` | Cross-model benchmark table across all 6 architectures |
| `GET` | `/api/model/shap` | Global SHAP feature ranking and attributions |
| `GET` | `/api/database/stats` | Telemetry stats on total logged predictions and batch jobs in PostgreSQL |
| `GET` | `/api/database/predictions` | Paginated query of historically logged customer predictions |

### 9.1 Sample Prediction Request
```bash
curl -X POST http://127.0.0.1:8001/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
  }'
```

### 9.2 Sample Prediction Response
```json
{
  "customerID": "CUST-NEW",
  "churn_prediction": 1,
  "churn_label": "Churn",
  "churn_probability": 0.7096,
  "retention_probability": 0.2904,
  "risk_level": "High",
  "risk_color": "#ef4444",
  "increasing_risk_factors": [
    {
      "feature": "num__tenure",
      "label": "Customer Tenure",
      "shap_value": 0.9782,
      "impact": "Increases Churn Risk"
    },
    {
      "feature": "cat__Contract_Month-to-month",
      "label": "Month-to-Month Contract",
      "shap_value": 0.665,
      "impact": "Increases Churn Risk"
    }
  ],
  "decreasing_risk_factors": [
    {
      "feature": "num__MonthlyCharges",
      "label": "Monthly Bill Amount",
      "shap_value": -0.3007,
      "impact": "Decreases Churn Risk"
    }
  ],
  "recommended_actions": [
    "Contract Upgrade Incentive: Offer a 15% discount on an annual contract or a locked-rate 1-year guarantee.",
    "Auto-Pay Enrollment: Provide a ₹350/month statement credit for switching from electronic check to automatic credit card or net banking.",
    "Onboarding VIP Care: Schedule a 30-day proactive customer success check-in call to resolve setup friction."
  ],
  "confidence_score": 71.0
}
```

---

## 10. Indian Currency System Implementation

The application formats all financial metrics according to Indian numbering and localization standards (`en-IN`):
- **Below ₹1,00,000**: Complete amount with Indian comma grouping (`₹12,500`, `₹75,000`, `₹79.85`).
- **Between ₹1,00,000 and ₹99,99,999**: Formatted in Lakhs (`₹2.5M` $\rightarrow$ `₹25 Lakh`, `₹850K` $\rightarrow$ `₹8.5 Lakh`).
- **Above ₹1,00,00,000**: Formatted in Crores (`₹16.06M` $\rightarrow$ `₹1.61 Cr`).
- Centralized utility implemented in `frontend/src/utils/formatters.js` ensuring underlying raw float precision is preserved while display formatting is localized.

---

## 11. Automated Testing & Verification

The project includes an end-to-end automated test suite in `tests/`:
```bash
PYTHONPATH=. .venv/bin/pytest -v tests/
```
```
tests/test_api.py::test_health_endpoint PASSED                           [  5%]
tests/test_api.py::test_predict_single_endpoint_valid PASSED             [ 10%]
tests/test_api.py::test_predict_single_endpoint_invalid_input PASSED     [ 15%]
tests/test_api.py::test_predict_batch_endpoint PASSED                    [ 20%]
tests/test_api.py::test_analytics_overview_endpoint PASSED               [ 25%]
tests/test_api.py::test_analytics_breakdown_endpoint PASSED              [ 30%]
tests/test_api.py::test_model_performance_endpoint PASSED                [ 35%]
tests/test_api.py::test_model_comparison_endpoint PASSED                 [ 40%]
tests/test_api.py::test_database_stats_endpoint PASSED                   [ 45%]
tests/test_api.py::test_database_predictions_endpoint PASSED             [ 50%]
tests/test_api.py::test_frontend_dist_served PASSED                      [ 55%]
tests/test_model.py::test_model_loaded_and_healthy PASSED                [ 60%]
tests/test_model.py::test_single_customer_prediction PASSED              [ 65%]
tests/test_model.py::test_batch_customer_prediction PASSED               [ 70%]
tests/test_model.py::test_risk_level_mapping PASSED                      [ 75%]
tests/test_model.py::test_inference_on_unseen_raw_records PASSED         [ 80%]
tests/test_preprocessing.py::test_clean_raw_dataset PASSED               [ 85%]
tests/test_preprocessing.py::test_prepare_raw_input_handles_missing_total_charges PASSED [ 90%]
tests/test_preprocessing.py::test_feature_engineering_transformer PASSED [ 95%]
tests/test_preprocessing.py::test_preprocessor_produces_54_features PASSED [100%]

======================== 20 passed, 1 warning in 1.45s =========================
```

---

## 12. Installation & Quickstart Guide

### 12.1 Prerequisites
- Python 3.10+ (Tested on Python 3.14.8)
- Node.js 18+ (Tested on Node.js v26)
- PostgreSQL 14+ (Local database named `churn_db` on port 5432)

### 12.2 Setup Environment
```bash
# 1. Clone and enter repository
cd customer-churn-prediction

# 2. Activate python virtual environment
source .venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install Frontend dependencies and build SPA
cd frontend
npm install
npm run build
cd ..
```

### 12.3 Run the Application
```bash
# Terminal 1: Start Backend API (Port 8001)
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8001 --reload

# Terminal 2: Start Frontend Development Server (Port 5173)
cd frontend
npm run dev
```

- **Web Dashboard**: `http://127.0.0.1:5173`
- **FastAPI Swagger Docs**: `http://127.0.0.1:8001/docs`
- **ReDoc Interactive Docs**: `http://127.0.0.1:8001/redoc`

---

## 13. Directory Structure

```
customer-churn-prediction/
├── backend/
│   └── app/
│       ├── __init__.py
│       ├── main.py                     # FastAPI entry point & SPA mount
│       ├── config.py                   # Configuration & artifact paths
│       ├── database.py                 # PostgreSQL engine & session pool
│       ├── models.py                   # SQLAlchemy ORM models
│       ├── schemas.py                  # Pydantic request/response models
│       ├── routers/
│       │   ├── health.py               # Health check endpoint
│       │   ├── predict.py              # Single & batch prediction endpoints
│       │   ├── analytics.py            # Dashboard metrics & breakdowns
│       │   ├── models.py               # Evaluation & SHAP endpoints
│       │   └── database.py             # Database history & stats endpoints
│       └── services/
│           ├── model_service.py        # Production inference & risk scoring
│           └── analytics_service.py    # Aggregated cohort analytics
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Raw dataset (7,043 rows)
├── documentation/
│   └── figures/                        # 16 visual figures (EDA, ROC, Confusion, SHAP)
├── frontend/
│   ├── dist/                           # Compiled production SPA assets
│   ├── src/
│   │   ├── components/                 # Sidebar, Navbar
│   │   ├── pages/                      # Dashboard, Predict, Batch, Performance, SHAP, Settings
│   │   ├── services/api.js             # Centralized Axios API client
│   │   ├── utils/formatters.js         # Indian numbering (₹, Lakh, Crore) formatters
│   │   ├── App.jsx                     # Core application layout & routing
│   │   └── main.jsx                    # React entrypoint
│   ├── package.json
│   └── vite.config.js
├── ml/
│   ├── notebooks/                      # Exploratory & pipeline notebooks (01 to 07)
│   │   ├── 01_project_setup_and_data_check.ipynb
│   │   ├── 02_preprocessing.ipynb
│   │   ├── 03_eda.ipynb
│   │   ├── 04_feature_engineering.ipynb
│   │   ├── 05_imbalance_and_hyperparameter_tuning.ipynb
│   │   ├── 06_final_model_training_and_evaluation.ipynb
│   │   └── 07_shap_explainability.ipynb
│   ├── preprocessing/
│   │   ├── data_prep.py                # Raw data loading & cleaning
│   │   └── feature_pipeline.py         # 54-feature engineering & ColumnTransformer
│   ├── training/
│   │   └── train.py                    # 6 models training, CV, hyperparameter tuning
│   ├── evaluation/
│   │   └── evaluate.py                 # ROC, PR curves, Confusion matrix, metrics JSON
│   ├── explainability/
│   │   └── explain.py                  # SHAP TreeExplainer & customer action mapping
│   └── saved_models/
│       ├── best_model.joblib           # Trained champion Gradient Boosting model
│       ├── preprocessor.joblib         # Fitted ColumnTransformer
│       ├── feature_pipeline.joblib     # Fitted FeatureEngineer
│       ├── feature_names.json          # 54 feature names
│       ├── model_metadata.json         # Hyperparameters & metadata
│       ├── models_comparison.json      # Cross-model benchmark metrics
│       ├── evaluation_metrics.json     # Full evaluation & curve coordinates
│       └── shap_global.json            # Global SHAP feature rankings
├── tests/
│   ├── test_preprocessing.py           # Preprocessing & transformation tests
│   ├── test_model.py                   # Model inference & SHAP tests
│   └── test_api.py                     # FastAPI endpoint integration tests
├── requirements.txt                    # Python dependencies
└── README.md                           # System documentation
```
