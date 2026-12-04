"""Analytics endpoints router providing aggregated executive business metrics."""
from fastapi import APIRouter
from backend.app.services.analytics_service import AnalyticsService

router = APIRouter(prefix="/api/analytics", tags=["Dashboard Analytics"])


@router.get("/overview", summary="Executive KPI Summary Cards")
def get_overview():
    """Returns top-level KPIs: total customers, churned, retained, churn rate, retention rate, spend."""
    analytics = AnalyticsService.get_instance()
    return analytics.get_overview_metrics()


@router.get("/breakdown", summary="Dimensional Churn Breakdowns")
def get_breakdowns():
    """Returns slice-and-dice aggregations across contracts, tenure cohorts, services, and billing."""
    analytics = AnalyticsService.get_instance()
    return analytics.get_breakdown_metrics()


@router.get("/samples", summary="Representative Customer Data Sample")
def get_samples(n: int = 15):
    """Returns real dataset samples for exploration and batch simulation."""
    analytics = AnalyticsService.get_instance()
    return analytics.get_sample_customers(n=n)
