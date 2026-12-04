"""Unit tests for data cleaning and feature engineering pipelines."""
import pytest
import pandas as pd
import numpy as np
from ml.preprocessing.data_prep import load_raw, clean
from ml.preprocessing.feature_pipeline import (
    FeatureEngineer,
    prepare_raw_input,
    load_and_preprocess_data,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


def test_clean_raw_dataset():
    raw = load_raw()
    assert len(raw) == 7043
    cleaned = clean(raw)
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert cleaned["Churn"].isna().sum() == 0
    assert set(cleaned["Churn"].unique()) == {0, 1}


def test_prepare_raw_input_handles_missing_total_charges():
    raw_dict = {
        "customerID": "TEST-01",
        "tenure": 0,
        "MonthlyCharges": 25.5,
        "Contract": "Month-to-month",
    }
    df = prepare_raw_input(raw_dict)
    assert df.loc[0, "TotalCharges"] == 0.0

    raw_dict_existing = {
        "customerID": "TEST-02",
        "tenure": 10,
        "MonthlyCharges": 50.0,
        "TotalCharges": None,
    }
    df2 = prepare_raw_input(raw_dict_existing)
    assert df2.loc[0, "TotalCharges"] == 500.0


def test_feature_engineering_transformer():
    sample_df = pd.DataFrame([
        {
            "tenure": 5,
            "MonthlyCharges": 25.0,
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
        },
        {
            "tenure": 55,
            "MonthlyCharges": 110.0,
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
        },
    ])
    fe = FeatureEngineer()
    res = fe.transform(sample_df)

    assert "TenureGroup" in res.columns
    assert "ChargeBand" in res.columns
    assert "TotalServices" in res.columns

    assert res.loc[0, "TenureGroup"] == "0-12"
    assert res.loc[0, "ChargeBand"] == "Low"
    assert res.loc[0, "TotalServices"] == 2

    assert res.loc[1, "TenureGroup"] == "49-72"
    assert res.loc[1, "ChargeBand"] == "Very High"
    assert res.loc[1, "TotalServices"] == 6


def test_preprocessor_produces_54_features():
    X_fe, y, preprocessor, X_train, X_test, y_train, y_test = load_and_preprocess_data()
    assert X_train.shape[1] == 54
    assert X_test.shape[1] == 54
    assert len(X_train) == 5634
    assert len(X_test) == 1409
