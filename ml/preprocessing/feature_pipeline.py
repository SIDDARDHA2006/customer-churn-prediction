"""Feature engineering and preprocessing pipeline for customer churn prediction."""
from pathlib import Path
from typing import Dict, List, Union, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from ml.preprocessing.data_prep import (
    load_raw,
    clean,
    TARGET,
    ID_COL,
    NUMERIC_FEATURES as BASE_NUMERIC,
    CATEGORICAL_FEATURES as BASE_CATEGORICAL,
)

# Service columns used to derive TotalServices
SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Engineered feature names
ENGINEERED_NUMERIC = ["TotalServices"]
ENGINEERED_CATEGORICAL = ["TenureGroup", "ChargeBand"]

# Final feature sets expected by the ColumnTransformer
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "TotalServices"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "TenureGroup", "ChargeBand"
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformer that adds domain-specific engineered features:
    - TenureGroup: Binned customer tenure into distinct loyalty stages
    - ChargeBand: Binned monthly charges into spend categories
    - TotalServices: Sum of active add-on digital services
    """

    def __init__(self):
        pass

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # TenureGroup: [-1, 12, 24, 48, 72] -> ["0-12", "13-24", "25-48", "49-72"]
        if "tenure" in df.columns:
            tenure_num = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
            df["TenureGroup"] = pd.cut(
                tenure_num,
                bins=[-1, 12, 24, 48, 72],
                labels=["0-12", "13-24", "25-48", "49-72"]
            ).astype(str)
        else:
            df["TenureGroup"] = "0-12"

        # ChargeBand: [0, 35, 70, 90, 120] -> ["Low", "Medium", "High", "Very High"]
        if "MonthlyCharges" in df.columns:
            mc_num = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0)
            df["ChargeBand"] = pd.cut(
                mc_num,
                bins=[0, 35, 70, 90, 150],
                labels=["Low", "Medium", "High", "Very High"],
                include_lowest=True
            ).astype(str)
        else:
            df["ChargeBand"] = "Low"

        # TotalServices: Count of 'Yes' across digital add-on services
        present_service_cols = [c for c in SERVICE_COLUMNS if c in df.columns]
        if present_service_cols:
            df["TotalServices"] = (df[present_service_cols] == "Yes").sum(axis=1)
        else:
            df["TotalServices"] = 0

        # Ensure numeric features have correct dtype
        for col in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "TotalServices"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # Drop redundant/raw ID columns if present
        cols_to_drop = [c for c in [ID_COL, TARGET, "AverageMonthlySpend"] if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        return df


def prepare_raw_input(data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]) -> pd.DataFrame:
    """Prepares and validates arbitrary raw input (dict, list of dicts, or DataFrame)
    into a standardized pandas DataFrame ready for feature engineering and transformation.
    """
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise ValueError(f"Unsupported input type: {type(data)}")

    # Standardize column types and clean strings
    str_cols = [
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
        else:
            df[col] = "No"

    # Numeric handling
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    else:
        df["SeniorCitizen"] = 0

    if "tenure" in df.columns:
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
    else:
        df["tenure"] = 0

    if "MonthlyCharges" in df.columns:
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
    else:
        df["MonthlyCharges"] = 0.0

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        # Handle zero tenure customers
        df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
        # If TotalCharges is still missing, estimate from tenure * MonthlyCharges
        df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
    else:
        df["TotalCharges"] = df["tenure"] * df["MonthlyCharges"]

    return df


def build_preprocessor() -> ColumnTransformer:
    """Creates the standard ColumnTransformer with StandardScaler and OneHotEncoder."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def load_and_preprocess_data() -> Tuple[pd.DataFrame, pd.Series, ColumnTransformer, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Loads raw data, executes feature engineering, splits train/test, and fits preprocessor.
    Guarantees exact reproduction of the 54 processed features and splits.
    """
    from sklearn.model_selection import train_test_split

    raw = load_raw()
    cleaned = clean(raw)

    fe = FeatureEngineer()
    y = cleaned[TARGET]
    X_raw = cleaned.drop(columns=[TARGET, ID_COL])
    X_fe = fe.transform(X_raw)

    # Stratified 80/20 train/test split matching notebook 04
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_fe, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train_raw)
    X_test_proc = preprocessor.transform(X_test_raw)

    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train = pd.DataFrame(X_train_proc, columns=feature_names, index=X_train_raw.index)
    X_test = pd.DataFrame(X_test_proc, columns=feature_names, index=X_test_raw.index)

    return X_fe, y, preprocessor, X_train, X_test, y_train, y_test
