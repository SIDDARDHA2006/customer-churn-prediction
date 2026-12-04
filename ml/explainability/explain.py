"""Model explainability using SHAP (SHapley Additive exPlanations)."""
import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Union

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from ml.preprocessing.feature_pipeline import (
    load_and_preprocess_data,
    prepare_raw_input,
    FeatureEngineer,
)


FEATURE_HUMAN_NAMES = {
    "num__tenure": "Customer Tenure",
    "num__MonthlyCharges": "Monthly Bill Amount",
    "num__TotalCharges": "Lifetime Spend",
    "num__TotalServices": "Total Active Add-on Services",
    "num__SeniorCitizen": "Senior Citizen Status",
    "cat__Contract_Month-to-month": "Month-to-Month Contract",
    "cat__Contract_One year": "One-Year Contract",
    "cat__Contract_Two year": "Two-Year Contract",
    "cat__InternetService_Fiber optic": "Fiber Optic Internet",
    "cat__InternetService_DSL": "DSL Internet",
    "cat__InternetService_No": "No Internet Service",
    "cat__PaymentMethod_Electronic check": "Electronic Check Payment",
    "cat__PaymentMethod_Mailed check": "Mailed Check Payment",
    "cat__PaymentMethod_Bank transfer (automatic)": "Automatic Bank Transfer",
    "cat__PaymentMethod_Credit card (automatic)": "Automatic Credit Card",
    "cat__TechSupport_No": "No Technical Support",
    "cat__TechSupport_Yes": "Active Technical Support",
    "cat__OnlineSecurity_No": "No Online Security",
    "cat__OnlineSecurity_Yes": "Active Online Security",
    "cat__OnlineBackup_No": "No Cloud Backup",
    "cat__OnlineBackup_Yes": "Active Cloud Backup",
    "cat__DeviceProtection_No": "No Device Protection",
    "cat__DeviceProtection_Yes": "Active Device Protection",
    "cat__PaperlessBilling_Yes": "Paperless Billing Enabled",
    "cat__PaperlessBilling_No": "Paper Billing",
    "cat__StreamingTV_Yes": "Streaming TV Subscribed",
    "cat__StreamingMovies_Yes": "Streaming Movies Subscribed",
    "cat__TenureGroup_0-12": "New Customer (0-12 Mo)",
    "cat__TenureGroup_13-24": "Developing Customer (1-2 Yrs)",
    "cat__TenureGroup_25-48": "Established Customer (2-4 Yrs)",
    "cat__TenureGroup_49-72": "Loyal Customer (4-6 Yrs)",
    "cat__ChargeBand_High": "High Monthly Charge Tier",
    "cat__ChargeBand_Very High": "Very High Monthly Charge Tier",
    "cat__ChargeBand_Medium": "Medium Monthly Charge Tier",
    "cat__ChargeBand_Low": "Low Monthly Charge Tier",
    "cat__MultipleLines_Yes": "Multiple Phone Lines",
    "cat__Partner_Yes": "Has Partner",
    "cat__Partner_No": "Single / No Partner",
    "cat__Dependents_Yes": "Has Dependents",
    "cat__Dependents_No": "No Dependents",
}


def clean_feature_name(raw_name: str) -> str:
    """Returns a clean business-friendly label for any feature."""
    if raw_name in FEATURE_HUMAN_NAMES:
        return FEATURE_HUMAN_NAMES[raw_name]
    clean = raw_name.replace("num__", "").replace("cat__", "")
    return clean.replace("_", " ")


class CustomerExplainer:
    """Explains churn predictions at global and individual customer level."""

    def __init__(self, model=None, preprocessor=None, feature_names=None):
        project_root = Path(__file__).resolve().parents[2]
        saved_dir = project_root / "ml" / "saved_models"

        if model is None:
            model = joblib.load(saved_dir / "best_model.joblib")
        if preprocessor is None:
            preprocessor = joblib.load(saved_dir / "preprocessor.joblib")
        if feature_names is None:
            with open(saved_dir / "feature_names.json") as f:
                feature_names = json.load(f)

        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(self.model)

    def explain_instance(
        self,
        processed_row: np.ndarray,
        raw_dict: Dict[str, Any] = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """Calculates SHAP values for a single customer and returns structured factors."""
        if processed_row.ndim == 1:
            processed_row = processed_row.reshape(1, -1)

        shap_vals = self.explainer.shap_values(processed_row)
        # Handle binary classification shapes
        if isinstance(shap_vals, list):
            sv = shap_vals[1][0]  # Positive class (Churn=1)
        elif shap_vals.ndim == 3:
            sv = shap_vals[0, :, 1]
        elif shap_vals.ndim == 2:
            sv = shap_vals[0]
        else:
            sv = np.array(shap_vals).ravel()

        factors = []
        for i, (fname, val) in enumerate(zip(self.feature_names, sv)):
            feat_val = float(processed_row[0, i])
            # Filter out non-active one-hot features (val == 0) unless it's numeric
            if fname.startswith("cat__") and abs(feat_val) < 1e-4:
                continue

            factors.append({
                "feature": fname,
                "label": clean_feature_name(fname),
                "shap_value": round(float(val), 4),
                "impact": "Increases Churn Risk" if val > 0 else "Decreases Churn Risk",
                "abs_impact": abs(float(val)),
            })

        # Sort by absolute SHAP impact
        increasing = sorted([f for f in factors if f["shap_value"] > 0], key=lambda x: x["shap_value"], reverse=True)
        decreasing = sorted([f for f in factors if f["shap_value"] < 0], key=lambda x: x["shap_value"])

        # Prescriptive retention recommendations
        recommendations = self._generate_recommendations(increasing, raw_dict)

        return {
            "increasing_risk_factors": increasing[:top_k],
            "decreasing_risk_factors": decreasing[:top_k],
            "recommendations": recommendations,
        }

    def _generate_recommendations(self, top_risk_factors: List[Dict[str, Any]], raw_dict: Dict[str, Any] = None) -> List[str]:
        """Generates dynamic business retention actions based on active churn drivers."""
        recs = []
        risk_feat_names = [f["feature"] for f in top_risk_factors]

        if any("Contract_Month-to-month" in f for f in risk_feat_names):
            recs.append("Contract Upgrade Incentive: Offer a 15% discount on an annual contract or a locked-rate 1-year guarantee.")

        if any("PaymentMethod_Electronic check" in f for f in risk_feat_names):
            recs.append("Auto-Pay Enrollment: Provide a ₹350/month statement credit for switching from electronic check to automatic credit card or bank transfer.")

        if any("tenure" in f or "TenureGroup_0-12" in f for f in risk_feat_names):
            recs.append("Onboarding VIP Care: Schedule a 30-day proactive customer success check-in call to resolve setup friction.")

        if any("TechSupport" in f for f in risk_feat_names):
            recs.append("Complimentary Tech Support: Add 3 months of complimentary 24/7 dedicated technical support.")

        if any("OnlineSecurity" in f or "OnlineBackup" in f for f in risk_feat_names):
            recs.append("Security & Backup Bundle: Offer free cyber-security and automated cloud backup for 6 months.")

        if any("MonthlyCharges" in f or "ChargeBand_High" in f or "ChargeBand_Very High" in f for f in risk_feat_names):
            recs.append("Bill Optimization Review: Perform a service tier review to optimize plan value without reducing core utility.")

        if not recs:
            recs.append("Routine Account Health Check: Maintain regular engagement and solicit feedback on service quality.")

        return recs[:3]


def generate_shap_artifacts() -> Dict[str, Any]:
    """Generates global SHAP summary visualizations and stores feature importance rankings."""
    project_root = Path(__file__).resolve().parents[2]
    saved_models_dir = project_root / "ml" / "saved_models"
    figures_dir = project_root / "documentation" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_fe, y, preprocessor, X_train, X_test, y_train, y_test = load_and_preprocess_data()
    with open(saved_models_dir / "feature_names.json") as f:
        feature_names = json.load(f)

    model = joblib.load(saved_models_dir / "best_model.joblib")
    explainer = shap.TreeExplainer(model)

    # Use a sample of test data for SHAP global analysis (fast & robust)
    sample_size = min(500, len(X_test))
    X_sample = X_test.iloc[:sample_size].copy()
    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        sv_class1 = shap_values[1]
    elif shap_values.ndim == 3:
        sv_class1 = shap_values[:, :, 1]
    else:
        sv_class1 = shap_values

    # Clean feature names for plotting
    clean_names = [clean_feature_name(n) for n in feature_names]
    X_sample_display = X_sample.copy()
    X_sample_display.columns = clean_names

    # 1. SHAP Summary Plot (Beeswarm)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        sv_class1,
        X_sample_display,
        max_display=15,
        show=False,
    )
    plt.title("SHAP Global Summary (Beeswarm) – Feature Impact on Churn", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(figures_dir / "15_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. SHAP Global Bar Plot (Mean Absolute Impact)
    mean_abs_shap = np.abs(sv_class1).mean(axis=0)
    shap_fi_df = pd.DataFrame({
        "feature": feature_names,
        "clean_name": clean_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    top15_shap = shap_fi_df.head(15).copy()

    plt.figure(figsize=(9, 6.5))
    plt.barh(top15_shap["clean_name"][::-1], top15_shap["mean_abs_shap"][::-1], color="#3b82f6")
    plt.xlabel("Mean |SHAP Value| (Average Impact Magnitude)", fontweight="bold")
    plt.title("Top 15 Churn Drivers by SHAP Importance", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(figures_dir / "16_shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save SHAP global importance JSON
    shap_global_list = [
        {
            "feature": row["feature"],
            "clean_name": row["clean_name"],
            "mean_abs_shap": round(float(row["mean_abs_shap"]), 5),
        }
        for _, row in shap_fi_df.head(25).iterrows()
    ]
    shap_json_path = saved_models_dir / "shap_global.json"
    with open(shap_json_path, "w") as f:
        json.dump(shap_global_list, f, indent=2)

    print(f"SHAP artifacts created successfully!")
    print(f" - Saved {figures_dir / '15_shap_summary.png'}")
    print(f" - Saved {figures_dir / '16_shap_importance.png'}")
    print(f" - Saved {shap_json_path}")

    return {
        "global_importance": shap_global_list,
    }


if __name__ == "__main__":
    generate_shap_artifacts()
