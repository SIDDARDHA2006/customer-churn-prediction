"""Dataset analytics service providing aggregated metrics for the executive dashboard."""
import logging
from typing import Dict, Any, List
import pandas as pd
import numpy as np

from backend.app.config import DATASET_PATH
from ml.preprocessing.data_prep import clean

logger = logging.getLogger("churn.analytics_service")


class AnalyticsService:
    """Pre-computes and caches dataset analytics for high-performance dashboard rendering."""

    _instance = None
    _cached_data = None

    @classmethod
    def get_instance(cls) -> "AnalyticsService":
        if cls._instance is None:
            cls._instance = AnalyticsService()
        return cls._instance

    def __init__(self):
        self.df = None
        self._load_and_aggregate()

    def _load_and_aggregate(self):
        try:
            if not DATASET_PATH.exists():
                raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

            raw = pd.read_csv(DATASET_PATH)
            self.df = clean(raw)
            logger.info("Loaded and cleaned dataset with %d rows", len(self.df))
        except Exception as e:
            logger.error("Failed to load dataset: %s", str(e), exc_info=True)
            raise

    def get_overview_metrics(self) -> Dict[str, Any]:
        """Calculates core KPI cards for the Executive Dashboard."""
        df = self.df
        total = len(df)
        churned = int(df["Churn"].sum())
        retained = total - churned
        churn_rate = round(churned / total * 100, 2)
        retention_rate = round(retained / total * 100, 2)

        avg_monthly = round(float(df["MonthlyCharges"].mean()), 2)
        avg_tenure = round(float(df["tenure"].mean()), 1)
        total_revenue = round(float(df["TotalCharges"].sum()), 2)

        return {
            "total_customers": total,
            "churned_customers": churned,
            "retained_customers": retained,
            "churn_rate": churn_rate,
            "retention_rate": retention_rate,
            "average_monthly_charges": avg_monthly,
            "average_tenure_months": avg_tenure,
            "total_revenue": total_revenue,
        }

    def get_breakdown_metrics(self) -> Dict[str, Any]:
        """Computes slice-and-dice aggregations for charts."""
        df = self.df.copy()

        # Contract analysis
        contract_grp = df.groupby("Contract")["Churn"].agg(
            total="count",
            churned="sum",
            churn_rate=lambda s: round(float(s.mean() * 100), 2),
        ).reset_index().to_dict(orient="records")

        # Tenure cohort analysis
        df["TenureCohort"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["0-12 Mo", "13-24 Mo", "25-48 Mo", "49-72 Mo"]
        )
        tenure_grp = df.groupby("TenureCohort", observed=False)["Churn"].agg(
            total="count",
            churned="sum",
            churn_rate=lambda s: round(float(s.mean() * 100), 2),
        ).reset_index().to_dict(orient="records")

        # Internet Service analysis
        internet_grp = df.groupby("InternetService")["Churn"].agg(
            total="count",
            churned="sum",
            churn_rate=lambda s: round(float(s.mean() * 100), 2),
        ).reset_index().to_dict(orient="records")

        # Payment Method analysis
        payment_grp = df.groupby("PaymentMethod")["Churn"].agg(
            total="count",
            churned="sum",
            churn_rate=lambda s: round(float(s.mean() * 100), 2),
        ).reset_index().to_dict(orient="records")

        # Service-wise impact comparison
        service_cols = [
            ("OnlineSecurity", "Online Security"),
            ("TechSupport", "Tech Support"),
            ("OnlineBackup", "Cloud Backup"),
            ("DeviceProtection", "Device Protection"),
            ("StreamingTV", "Streaming TV"),
            ("StreamingMovies", "Streaming Movies"),
        ]
        service_analysis = []
        for col, label in service_cols:
            yes_rate = round(float(df[df[col] == "Yes"]["Churn"].mean() * 100), 2)
            no_rate = round(float(df[df[col] == "No"]["Churn"].mean() * 100), 2)
            service_analysis.append({
                "service": label,
                "with_service_churn_rate": yes_rate,
                "without_service_churn_rate": no_rate,
                "risk_reduction": round(no_rate - yes_rate, 2),
            })

        # Charge distribution histogram (binned in INR)
        df["ChargeBucket"] = pd.cut(
            df["MonthlyCharges"],
            bins=[18, 35, 55, 75, 95, 120],
            labels=["₹18-35", "₹35-55", "₹55-75", "₹75-95", "₹95-120"]
        )
        charge_grp = df.groupby("ChargeBucket", observed=False)["Churn"].agg(
            total="count",
            churned="sum",
            churn_rate=lambda s: round(float(s.mean() * 100), 2),
        ).reset_index().to_dict(orient="records")

        return {
            "contracts": contract_grp,
            "tenure_cohorts": tenure_grp,
            "internet_services": internet_grp,
            "payment_methods": payment_grp,
            "service_comparison": service_analysis,
            "charge_distribution": charge_grp,
        }

    def get_sample_customers(self, n: int = 10) -> List[Dict[str, Any]]:
        """Returns sample customer records representing various risk profiles."""
        sample_df = self.df.sample(min(n, len(self.df)), random_state=42).copy()
        # Format for API
        records = sample_df.to_dict(orient="records")
        for r in records:
            r["customerID"] = str(r["customerID"])
            r["tenure"] = int(r["tenure"])
            r["MonthlyCharges"] = float(r["MonthlyCharges"])
            r["TotalCharges"] = float(r["TotalCharges"])
        return records
