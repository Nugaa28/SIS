
import numpy as np

from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.ai.forecasting.config import MODEL_CONFIG


def train_forecasting_model(series):
    if len(series) < 14:
        raise ValueError(
            "At least 14 observations are required."
        )

    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("Training series contains invalid values.")

    if (series < 0).any():
        raise ValueError("Training series contains negative values.")

    model = ExponentialSmoothing(
        series,
        trend=MODEL_CONFIG["trend"],
        damped_trend=MODEL_CONFIG["damped_trend"],
        seasonal=MODEL_CONFIG["seasonal"],
        seasonal_periods=MODEL_CONFIG["seasonal_periods"],
        initialization_method=MODEL_CONFIG[
            "initialization_method"
        ],
    )

    fitted_model = model.fit(
        optimized=MODEL_CONFIG["optimized"]
    )

    return fitted_model


def generate_forecast(fitted_model, horizon):
    if not isinstance(horizon, int) or isinstance(horizon, bool):
        raise ValueError("Forecast horizon must be an integer.")

    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1.")

    forecast = fitted_model.forecast(steps=horizon)

    values = np.asarray(forecast, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Forecast contains invalid values.")

    values = np.maximum(
        values,
        MODEL_CONFIG["forecast_floor"]
    )

    return values
