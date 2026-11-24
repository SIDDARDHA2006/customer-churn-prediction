"""Shared data loading and cleaning for the churn project."""
from pathlib import Path
import pandas as pd

TARGET = "Churn"
ID_COL = "customerID"
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_FEATURES = ["SeniorCitizen"]  # already 0/1
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def find_project_root(start=None) -> Path:
    root = Path(start or Path.cwd()).resolve()
    while not (root / "dataset").exists() and root != root.parent:
        root = root.parent
    return root


def load_raw() -> pd.DataFrame:
    path = find_project_root() / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic cleaning only (no statistics learned from data -> no leakage)."""
    df = df.copy()
    # Remove stray whitespace in text columns
    for col in [ID_COL, TARGET, "TotalCharges"] + CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()
    # TotalCharges: blank text -> NaN -> 0 for customers with tenure 0 (not billed yet)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    new_customer = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[new_customer, "TotalCharges"] = 0.0
    if df["TotalCharges"].isna().any():
        raise ValueError("Unexpected missing TotalCharges for customers with tenure > 0")
    # Target: Yes -> 1, No -> 0
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    if df[TARGET].isna().any():
        raise ValueError("Unexpected values in Churn column")
    return df
