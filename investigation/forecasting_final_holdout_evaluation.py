
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/processed/daily_product_sales.csv")

OUTPUT_DIR = Path(
    "reports/ai_ml/forecasting/final_evaluation"
)

TARGET = "net_product_revenue"

TEST_RATIO = 0.20
SEASONAL_PERIOD = 7


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    denominator = np.abs(actual).sum()

    return {
        "mae": np.abs(errors).mean(),
        "rmse": np.sqrt(np.mean(errors ** 2)),
        "wape_percent": (
            np.abs(errors).sum() / denominator * 100
            if denominator != 0 else np.nan
        ),
        "mean_error_bias": errors.mean(),
        "negative_forecasts": int((predicted < 0).sum()),
    }


# ============================================================
# LOAD DATA
# ============================================================

print("\n[1] LOADING DATA")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"],
)

df = (
    df.sort_values("date")
    .set_index("date")
)

y = df[TARGET].astype(float).asfreq("D")

if y.isna().any():
    raise ValueError("Missing values detected in target.")

split_idx = int(len(y) * (1 - TEST_RATIO))

y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

print(f"Total observations : {len(y)}")
print(f"Training           : {len(y_train)}")
print(f"Testing            : {len(y_test)}")

print(
    f"Training period    : "
    f"{y_train.index.min().date()} "
    f"to {y_train.index.max().date()}"
)

print(
    f"Testing period     : "
    f"{y_test.index.min().date()} "
    f"to {y_test.index.max().date()}"
)


# ============================================================
# MODEL 1: SEASONAL NAIVE 7
# ============================================================

print("\n[2] SEASONAL NAIVE 7")

last_season = y_train.iloc[-SEASONAL_PERIOD:].to_numpy()

repetitions = int(
    np.ceil(len(y_test) / SEASONAL_PERIOD)
)

seasonal_naive_forecast = np.tile(
    last_season,
    repetitions,
)[:len(y_test)]


# ============================================================
# MODEL 2: HOLT-WINTERS ADDITIVE TREND
# ============================================================

print("\n[3] FITTING HOLT-WINTERS ADDITIVE TREND")

model = ExponentialSmoothing(
    y_train,
    trend="add",
    seasonal="add",
    seasonal_periods=SEASONAL_PERIOD,
    damped_trend=False,
    initialization_method="estimated",
)

fitted_model = model.fit(optimized=True)

hw_raw_forecast = np.asarray(
    fitted_model.forecast(len(y_test)),
    dtype=float,
)

hw_clipped_forecast = np.clip(
    hw_raw_forecast,
    0,
    None,
)

print("Forecast generated successfully.")


# ============================================================
# EVALUATION
# ============================================================

print("\n[4] CALCULATING METRICS")

actual = y_test.to_numpy()

models = {
    "seasonal_naive_7": seasonal_naive_forecast,
    "hw_additive_trend_raw": hw_raw_forecast,
    "hw_additive_trend_clipped": hw_clipped_forecast,
}

metrics_results = []

for model_name, forecast in models.items():

    metrics = calculate_metrics(
        actual,
        forecast,
    )

    metrics_results.append({
        "model": model_name,
        **metrics,
    })

metrics_df = pd.DataFrame(metrics_results)

print(metrics_df.to_string(index=False))


# ============================================================
# PREDICTIONS
# ============================================================

print("\n[5] BUILDING PREDICTION TABLE")

predictions_df = pd.DataFrame({
    "date": y_test.index,
    "actual": actual,
    "seasonal_naive_7": seasonal_naive_forecast,
    "hw_additive_trend_raw": hw_raw_forecast,
    "hw_additive_trend_clipped": hw_clipped_forecast,
})

predictions_df["raw_error"] = (
    predictions_df["actual"]
    - predictions_df["hw_additive_trend_raw"]
)

predictions_df["clipped_error"] = (
    predictions_df["actual"]
    - predictions_df["hw_additive_trend_clipped"]
)


# ============================================================
# WEEKLY PERFORMANCE
# ============================================================

print("\n[6] WEEKLY PERFORMANCE")

weekly_df = predictions_df.copy()

weekly_df["week"] = (
    weekly_df["date"]
    .dt.to_period("W")
    .astype(str)
)

weekly_results = []

for week, group in weekly_df.groupby("week"):

    actual_week = group["actual"].to_numpy()

    for model_name, column in [
        ("seasonal_naive_7", "seasonal_naive_7"),
        ("hw_additive_trend_clipped", "hw_additive_trend_clipped"),
    ]:

        forecast_week = group[column].to_numpy()

        metrics = calculate_metrics(
            actual_week,
            forecast_week,
        )

        weekly_results.append({
            "week": week,
            "model": model_name,
            **metrics,
        })

weekly_metrics_df = pd.DataFrame(weekly_results)


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n[7] SAVING RESULTS")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

metrics_df.to_csv(
    OUTPUT_DIR / "final_holdout_metrics.csv",
    index=False,
)

predictions_df.to_csv(
    OUTPUT_DIR / "final_holdout_predictions.csv",
    index=False,
)

weekly_metrics_df.to_csv(
    OUTPUT_DIR / "weekly_metrics.csv",
    index=False,
)


# ============================================================
# VISUALIZATION
# ============================================================

print("\n[8] GENERATING PLOT")

plt.figure(figsize=(15, 6))

plt.plot(
    predictions_df["date"],
    predictions_df["actual"],
    label="Actual",
)

plt.plot(
    predictions_df["date"],
    predictions_df["seasonal_naive_7"],
    label="Seasonal Naive 7",
    alpha=0.8,
)

plt.plot(
    predictions_df["date"],
    predictions_df["hw_additive_trend_clipped"],
    label="Holt-Winters Clipped",
    alpha=0.9,
)

plt.title("Final Holdout Forecast Comparison")
plt.xlabel("Date")
plt.ylabel("Net Product Revenue")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_holdout_comparison.png",
    dpi=150,
)

plt.close()


# ============================================================
# SUMMARY
# ============================================================

print("\n[9] FINAL EVALUATION SUMMARY")

best = metrics_df.sort_values(
    "wape_percent"
).iloc[0]

print(f"Best model by WAPE : {best['model']}")
print(f"WAPE               : {best['wape_percent']:.3f}%")
print(f"MAE                : {best['mae']:.2f}")
print(f"RMSE               : {best['rmse']:.2f}")

print("\nFinal holdout evaluation completed.")
print(f"Output directory: {OUTPUT_DIR}")
