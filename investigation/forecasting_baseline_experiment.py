
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "daily_product_sales.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "ai_ml"
    / "forecasting"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "net_product_revenue"

TEST_SIZE = 0.20
SEASONAL_PERIOD = 7


# =====================================================
# 2. LOAD AND VALIDATE DATA
# =====================================================

print("[1] LOADING DATA")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

if df[TARGET].isna().any():
    raise ValueError("Missing target values detected.")

if (df[TARGET] < 0).any():
    raise ValueError("Negative target values detected.")

print("Observations:", len(df))
print("Target:", TARGET)


# =====================================================
# 3. CHRONOLOGICAL SPLIT
# =====================================================

print("\n[2] CHRONOLOGICAL SPLIT")

split_index = int(len(df) * (1 - TEST_SIZE))

train = df.iloc[:split_index].copy().reset_index(drop=True)
test = df.iloc[split_index:].copy().reset_index(drop=True)

y_train = train[TARGET].astype(float)
y_test = test[TARGET].astype(float)

print("Training observations:", len(train))
print("Testing observations:", len(test))

print("Train end:", train["date"].max())
print("Test start:", test["date"].min())


# =====================================================
# 4. GENERATE BASELINE FORECASTS
# =====================================================

print("\n[3] GENERATING BASELINES")

predictions = {}


# A. Naive

last_value = y_train.iloc[-1]

predictions["naive"] = np.repeat(
    last_value,
    len(y_test)
)


# B. Seasonal Naive 7

history = y_train.tolist()
seasonal_predictions = []

for _ in range(len(y_test)):

    prediction = history[-SEASONAL_PERIOD]

    seasonal_predictions.append(prediction)

    history.append(prediction)

predictions["seasonal_naive_7"] = np.array(
    seasonal_predictions
)


# C. Moving Average 7

history = y_train.tolist()
moving_predictions = []

for _ in range(len(y_test)):

    prediction = np.mean(history[-SEASONAL_PERIOD:])

    moving_predictions.append(prediction)

    history.append(prediction)

predictions["moving_average_7"] = np.array(
    moving_predictions
)


# D. Day-of-Week Average

weekday_means = (
    train.assign(
        weekday=train["date"].dt.day_of_week
    )
    .groupby("weekday")[TARGET]
    .mean()
)

predictions["day_of_week_average"] = (
    test["date"]
    .dt.day_of_week
    .map(weekday_means)
    .to_numpy()
)


# =====================================================
# 5. EVALUATION METRICS
# =====================================================

print("\n[4] MODEL EVALUATION")


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted arrays have different lengths."
        )

    error = actual - predicted

    mae = np.mean(np.abs(error))

    rmse = np.sqrt(np.mean(error ** 2))

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(error)) / total_actual * 100
        if total_actual > 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
    }


results = []

for model_name, predicted in predictions.items():

    metrics = calculate_metrics(
        y_test,
        predicted
    )

    results.append({
        "model": model_name,
        **metrics
    })


results_df = (
    pd.DataFrame(results)
    .sort_values("WAPE")
    .reset_index(drop=True)
)


# =====================================================
# 6. SAVE RESULTS
# =====================================================

results_path = OUTPUT_DIR / "baseline_metrics.csv"

results_df.to_csv(
    results_path,
    index=False
)


# Reset index explicitly to prevent Pandas index alignment issues.
forecast_df = pd.DataFrame({
    "date": test["date"].reset_index(drop=True),
    "actual": y_test.reset_index(drop=True),
})

for model_name, predicted in predictions.items():

    forecast_df[model_name] = predicted


forecast_path = OUTPUT_DIR / "baseline_predictions.csv"

forecast_df.to_csv(
    forecast_path,
    index=False
)


# =====================================================
# 7. DISPLAY RESULTS
# =====================================================

print("\nBASELINE RESULTS")

print(
    results_df.round(3).to_string(index=False)
)

print("\nBEST BASELINE:", results_df.iloc[0]["model"])

print("\nSaved metrics:", results_path)
print("Saved predictions:", forecast_path)

print("\nDONE.")
