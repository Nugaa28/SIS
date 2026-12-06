
from src.ai.segmentation.service import segment_customers
from src.ai.recommendation.service import recommend
from src.ai.forecasting.service import forecast


def run_segmentation(payload):
    """
    Execute customer segmentation service.
    """
    return segment_customers(payload)


def run_recommendation(payload):
    """
    Execute product recommendation service.
    """
    return recommend(payload)


def run_forecasting(payload):
    """
    Execute sales forecasting service.
    """
    return forecast(payload)


def run_ai_service(service_name, payload):
    """
    Unified entry point for SIS AI services.
    """

    services = {
        "segmentation": run_segmentation,
        "recommendation": run_recommendation,
        "forecasting": run_forecasting,
    }

    if service_name not in services:
        raise ValueError(
            f"Unknown AI service: {service_name}. "
            f"Available services: {list(services.keys())}"
        )

    return services[service_name](payload)
