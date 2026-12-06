
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "daily_product_sales.csv"
)

MODEL_DIR = PROJECT_ROOT / "models" / "forecasting"
MODEL_PATH = MODEL_DIR / "sales_forecasting.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

TARGET = "net_product_revenue"
DATE_COLUMN = "date"

MODEL_CONFIG = {
    "trend": "add",
    "damped_trend": False,
    "seasonal": "add",
    "seasonal_periods": 7,
    "initialization_method": "estimated",
    "optimized": True,
    "forecast_floor": 0.0,
}

MIN_TRAINING_OBSERVATIONS = 14
MAX_FORECAST_HORIZON = 90
