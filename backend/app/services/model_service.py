"""Production Inference Pipeline and Model Service."""
import json
import logging
from typing import Dict, Any, List, Optional
import joblib
import numpy as np
import pandas as pd

from backend.app.config import (
    BEST_MODEL_PATH,
    PREPROCESSOR_PATH,
    FEATURE_PIPELINE_PATH,
    FEATURE_NAMES_PATH,
    MODEL_METADATA_PATH,
)
from backend.app.schemas import (
    CustomerInput,
    SinglePredictionResponse,
    ContributingFactor,
    BatchPredictionResponse,
    BatchPredictionSummary,
)
from ml.preprocessing.feature_pipeline import (
    prepare_raw_input,
    FeatureEngineer,
)
from ml.explainability.explain import CustomerExplainer

logger = logging.getLogger("churn.model_service")


def get_risk_level(prob: float) -> tuple[str, str]:
    """Maps churn probability to risk tier and badge hex color."""
    if prob < 0.25:
        return "Low", "#10b981"
    elif prob < 0.50:
        return "Medium", "#f59e0b"
    elif prob < 0.75:
        return "High", "#ef4444"
    else:
        return "Critical", "#991b1b"


class ModelService:
    """Encapsulates model loading, feature preparation, inference, and explainability."""

    _instance: Optional["ModelService"] = None

    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.feature_engineer = None
        self.feature_names = []
        self.metadata = {}
        self.explainer = None
        self._load_artifacts()

    @classmethod
    def get_instance(cls) -> "ModelService":
        if cls._instance is None:
            cls._instance = ModelService()
        return cls._instance

    def _load_artifacts(self):
        """Loads serialized model, transformers, and explainability engine."""
        try:
            if not BEST_MODEL_PATH.exists():
                raise FileNotFoundError(f"Model file not found at {BEST_MODEL_PATH}")

            self.model = joblib.load(BEST_MODEL_PATH)
            self.preprocessor = joblib.load(PREPROCESSOR_PATH)
            self.feature_engineer = (
                joblib.load(FEATURE_PIPELINE_PATH)
                if FEATURE_PIPELINE_PATH.exists()
                else FeatureEngineer()
            )

            with open(FEATURE_NAMES_PATH) as f:
                self.feature_names = json.load(f)

            if MODEL_METADATA_PATH.exists():
                with open(MODEL_METADATA_PATH) as f:
                    self.metadata = json.load(f)

            # Initialize SHAP explainer
            self.explainer = CustomerExplainer(
                model=self.model,
                preprocessor=self.preprocessor,
                feature_names=self.feature_names,
            )
            logger.info("ModelService initialized successfully with %d features", len(self.feature_names))
        except Exception as e:
            logger.error("Failed to load model artifacts: %s", str(e), exc_info=True)
            raise

    def is_healthy(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    def preprocess_raw(self, raw_data: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Transforms arbitrary raw customer records into the 54 model-ready features."""
        df_prepared = prepare_raw_input(raw_data)
        df_fe = self.feature_engineer.transform(df_prepared)
        processed_arr = self.preprocessor.transform(df_fe)
        processed_df = pd.DataFrame(processed_arr, columns=self.feature_names)
        return df_fe, processed_df

    def predict_single(self, customer: CustomerInput) -> SinglePredictionResponse:
        """Runs end-to-end inference for a single customer record."""
        cust_dict = customer.model_dump()
        cid = cust_dict.get("customerID") or "CUST-NEW"

        _, processed_df = self.preprocess_raw(cust_dict)
        pred_class = int(self.model.predict(processed_df)[0])
        prob_churn = float(self.model.predict_proba(processed_df)[0, 1])
        prob_retention = round(1.0 - prob_churn, 4)
        prob_churn = round(prob_churn, 4)

        risk_tier, risk_hex = get_risk_level(prob_churn)
        confidence = round(max(prob_churn, prob_retention) * 100, 1)

        # Generate customer-specific SHAP explanation & prescriptive actions
        explanation = self.explainer.explain_instance(
            processed_row=processed_df.to_numpy()[0],
            raw_dict=cust_dict,
            top_k=5,
        )

        inc_factors = [ContributingFactor(**f) for f in explanation["increasing_risk_factors"]]
        dec_factors = [ContributingFactor(**f) for f in explanation["decreasing_risk_factors"]]

        return SinglePredictionResponse(
            customerID=cid,
            churn_prediction=pred_class,
            churn_label="Churn" if pred_class == 1 else "Retained",
            churn_probability=prob_churn,
            retention_probability=prob_retention,
            risk_level=risk_tier,
            risk_color=risk_hex,
            increasing_risk_factors=inc_factors,
            decreasing_risk_factors=dec_factors,
            recommended_actions=explanation["recommendations"],
            confidence_score=confidence,
        )

    def predict_batch(self, customers: List[CustomerInput]) -> BatchPredictionResponse:
        """Performs optimized batch inference over multiple customer records."""
        dicts = [c.model_dump() for c in customers]
        _, processed_df = self.preprocess_raw(dicts)

        preds = self.model.predict(processed_df)
        probs = self.model.predict_proba(processed_df)[:, 1]
        processed_arr = processed_df.to_numpy()

        results: List[SinglePredictionResponse] = []
        high_risk_count = 0
        churn_count = 0

        for i, (p, prob, c_dict) in enumerate(zip(preds, probs, dicts)):
            cid = c_dict.get("customerID") or f"CUST-{i+1:04d}"
            prob_churn = round(float(prob), 4)
            prob_ret = round(1.0 - prob_churn, 4)
            pred_class = int(p)
            if pred_class == 1:
                churn_count += 1

            risk_tier, risk_hex = get_risk_level(prob_churn)
            if risk_tier in ("High", "Critical"):
                high_risk_count += 1

            # Individual SHAP explanation (top 3 for batch performance)
            explanation = self.explainer.explain_instance(
                processed_row=processed_arr[i],
                raw_dict=c_dict,
                top_k=3,
            )

            inc_factors = [ContributingFactor(**f) for f in explanation["increasing_risk_factors"]]
            dec_factors = [ContributingFactor(**f) for f in explanation["decreasing_risk_factors"]]

            results.append(
                SinglePredictionResponse(
                    customerID=cid,
                    churn_prediction=pred_class,
                    churn_label="Churn" if pred_class == 1 else "Retained",
                    churn_probability=prob_churn,
                    retention_probability=prob_ret,
                    risk_level=risk_tier,
                    risk_color=risk_hex,
                    increasing_risk_factors=inc_factors,
                    decreasing_risk_factors=dec_factors,
                    recommended_actions=explanation["recommendations"],
                    confidence_score=round(max(prob_churn, prob_ret) * 100, 1),
                )
            )

        total = len(results)
        summary = BatchPredictionSummary(
            total_records=total,
            predicted_churn_count=churn_count,
            predicted_retained_count=total - churn_count,
            average_churn_probability=round(float(np.mean(probs)), 4) if total > 0 else 0.0,
            high_risk_count=high_risk_count,
        )

        return BatchPredictionResponse(
            summary=summary,
            predictions=results,
        )
