
from datetime import timedelta

from src.ai.forecasting.inference import (
    forecast_sales,
    get_model_metadata,
)


def forecast(payload):
    """
    Standard service interface for sales forecasting.

    Expected payload:
    {
        "horizon": 7
    }
    """

    if not isinstance(payload, dict):
        raise ValueError("Payload must be a dictionary.")

    horizon = payload.get("horizon", 7)

    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise ValueError("Horizon must be an integer.")

    metadata = get_model_metadata()

    predictions = forecast_sales(horizon)

    training_end = metadata.get("training_end")

    if not training_end:
        raise ValueError("Training end date is missing from metadata.")

    start_date = (
        __import__("datetime").date.fromisoformat(training_end)
        + timedelta(days=1)
    )

    results = []

    for index, value in enumerate(predictions):
        forecast_date = start_date + timedelta(days=index)

        results.append({
            "date": forecast_date.isoformat(),
            "predicted_revenue": round(float(value), 2),
        })

    return {
        "status": "success",
        "model": metadata.get("model_name", "Sales Forecasting"),
        "target": metadata.get("target"),
        "horizon": horizon,
        "forecast_start": results[0]["date"],
        "forecast_end": results[-1]["date"],
        "forecasts": results,
    }
