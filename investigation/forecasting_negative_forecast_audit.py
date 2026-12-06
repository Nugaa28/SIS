
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/ai_ml/forecasting/rolling_origin/rolling_origin_predictions.csv"
)

OUTPUT_DIR = Path(
    "reports/ai_ml/forecasting/rolling_origin/negative_forecast_audit"
)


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

print("\n[1] LOADING ROLLING-ORIGIN PREDICTIONS")

df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["date"],
)

hw = (
    df[df["model"] == "hw_additive_trend"]
    .copy()
    .sort_values(["fold", "date"])
    .reset_index(drop=True)
)

print(f"Holt-Winters predictions: {len(hw)}")


# ============================================================
# IDENTIFY NEGATIVE FORECASTS
# ============================================================

print("\n[2] IDENTIFYING NEGATIVE FORECASTS")

negative = hw[hw["predicted"] < 0].copy()

print(f"Negative forecasts: {len(negative)}")

if len(negative) > 0:

    print(
        negative[
            ["fold", "date", "actual", "predicted", "error"]
        ].to_string(index=False)
    )

    negative["negative_magnitude"] = (
        negative["predicted"].abs()
    )

    print("\nNegative forecast summary:")
    print(
        negative["negative_magnitude"].describe().to_string()
    )

else:
    print("No negative forecasts found.")


# ============================================================
# CREATE CLIPPED FORECAST
# ============================================================

print("\n[3] SIMULATING NON-NEGATIVE FORECAST")

hw["predicted_clipped"] = hw["predicted"].clip(lower=0)

hw["clipping_adjustment"] = (
    hw["predicted_clipped"] - hw["predicted"]
)

print(
    f"Forecasts adjusted: "
    f"{(hw['clipping_adjustment'] > 0).sum()}"
)

print(
    f"Total upward adjustment: "
    f"{hw['clipping_adjustment'].sum():.2f}"
)


# ============================================================
# POOLED COMPARISON
# ============================================================

print("\n[4] POOLED METRIC COMPARISON")

raw_metrics = calculate_metrics(
    hw["actual"],
    hw["predicted"],
)

clipped_metrics = calculate_metrics(
    hw["actual"],
    hw["predicted_clipped"],
)

comparison = pd.DataFrame([
    {
        "strategy": "raw_holt_winters",
        **raw_metrics,
    },
    {
        "strategy": "clipped_at_zero",
        **clipped_metrics,
    },
])

print(comparison.to_string(index=False))


# ============================================================
# PER-FOLD COMPARISON
# ============================================================

print("\n[5] PER-FOLD COMPARISON")

fold_results = []

for fold, group in hw.groupby("fold"):

    raw = calculate_metrics(
        group["actual"],
        group["predicted"],
    )

    clipped = calculate_metrics(
        group["actual"],
        group["predicted_clipped"],
    )

    fold_results.append({
        "fold": fold,
        "raw_wape": raw["wape_percent"],
        "clipped_wape": clipped["wape_percent"],
        "raw_mae": raw["mae"],
        "clipped_mae": clipped["mae"],
        "raw_rmse": raw["rmse"],
        "clipped_rmse": clipped["rmse"],
        "negative_forecasts": raw["negative_forecasts"],
    })

fold_comparison = pd.DataFrame(fold_results)

print(fold_comparison.to_string(index=False))


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n[6] SAVING RESULTS")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

negative.to_csv(
    OUTPUT_DIR / "negative_forecasts.csv",
    index=False,
)

hw.to_csv(
    OUTPUT_DIR / "forecast_clipping_comparison.csv",
    index=False,
)

comparison.to_csv(
    OUTPUT_DIR / "pooled_metrics_comparison.csv",
    index=False,
)

fold_comparison.to_csv(
    OUTPUT_DIR / "fold_metrics_comparison.csv",
    index=False,
)

print("\nNegative forecast audit completed.")
print(f"Output directory: {OUTPUT_DIR}")
