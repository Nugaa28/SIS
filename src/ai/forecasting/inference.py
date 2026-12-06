
import json
import joblib

from src.ai.forecasting.config import (
    MODEL_PATH,
    METADATA_PATH,
    MAX_FORECAST_HORIZON,
)
from src.ai.forecasting.model import generate_forecast


_LOADED_MODEL = None


def load_model():
    global _LOADED_MODEL

    if _LOADED_MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Forecasting model not found: {MODEL_PATH}"
            )

        _LOADED_MODEL = joblib.load(MODEL_PATH)

    return _LOADED_MODEL


def forecast_sales(horizon=7):
    if not isinstance(horizon, int) or isinstance(horizon, bool):
        raise ValueError("Forecast horizon must be an integer.")

    if horizon < 1 or horizon > MAX_FORECAST_HORIZON:
        raise ValueError(
            f"Forecast horizon must be between 1 and "
            f"{MAX_FORECAST_HORIZON} days."
        )

    model = load_model()

    return generate_forecast(
        fitted_model=model,
        horizon=horizon
    )


def get_model_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Forecasting metadata not found: {METADATA_PATH}"
        )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)
