
import json
from datetime import datetime, timezone

import joblib
import statsmodels

from src.ai.forecasting.config import (
    MODEL_DIR,
    MODEL_PATH,
    METADATA_PATH,
    MODEL_CONFIG,
    TARGET,
    DATA_PATH,
)
from src.ai.forecasting.data_loader import load_daily_sales
from src.ai.forecasting.model import train_forecasting_model


def main():
    print("[1] LOADING DATA")

    series = load_daily_sales()

    print("Observations:", len(series))
    print("Date range:", series.index.min(), "to", series.index.max())

    print("\n[2] TRAINING MODEL")

    model = train_forecasting_model(series)

    print("Model:", type(model).__name__)

    print("\n[3] SAVING ARTIFACT")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_name": "Sales Forecasting",
        "algorithm": "Holt-Winters Exponential Smoothing",
        "target": TARGET,
        "dataset": str(DATA_PATH),
        "training_observations": len(series),
        "training_start": str(series.index.min().date()),
        "training_end": str(series.index.max().date()),
        "model_config": MODEL_CONFIG,
        "frequency": "D",
        "forecast_horizon_max": 90,
        "statsmodels_version": statsmodels.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("Model saved:", MODEL_PATH)
    print("Metadata saved:", METADATA_PATH)

    print("\nDONE.")


if __name__ == "__main__":
    main()
