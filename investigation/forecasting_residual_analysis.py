
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/processed/daily_product_sales.csv")

PREDICTIONS_PATH = Path(
    "reports/ai_ml/forecasting/holt_winters/holt_winters_predictions.csv"
)

OUTPUT_DIR = Path(
    "reports/ai_ml/forecasting/holt_winters/diagnostics"
)

TARGET = "net_product_revenue"
TEST_RATIO = 0.20
SEASONAL_PERIOD = 7


# ============================================================
# LOAD DATA
# ============================================================

print("\n[1] LOADING DATA")

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

y = df[TARGET].astype(float)

split_idx = int(len(y) * (1 - TEST_RATIO))

y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

print(f"Total observations : {len(y)}")
print(f"Training           : {len(y_train)}")
print(f"Testing            : {len(y_test)}")


# ============================================================
# FIT HOLT-WINTERS ADDITIVE TREND
# ============================================================

print("\n[2] FITTING HOLT-WINTERS ADDITIVE TREND")

model = ExponentialSmoothing(
    y_train,
    trend="add",
    seasonal="add",
    seasonal_periods=SEASONAL_PERIOD,
    damped_trend=False,
    initialization_method="estimated",
)

fitted_model = model.fit(optimized=True)

fitted_values = pd.Series(
    np.asarray(fitted_model.fittedvalues),
    index=y_train.index,
)

residuals = y_train - fitted_values

print("Model fitted successfully.")


# ============================================================
# IN-SAMPLE RESIDUAL SUMMARY
# ============================================================

print("\n[3] IN-SAMPLE RESIDUAL SUMMARY")

residual_summary = pd.DataFrame(
    [{
        "observations": len(residuals),
        "mean_residual": residuals.mean(),
        "std_residual": residuals.std(),
        "mae": np.abs(residuals).mean(),
        "rmse": np.sqrt(np.mean(residuals ** 2)),
        "min_residual": residuals.min(),
        "max_residual": residuals.max(),
    }]
)

print(residual_summary.to_string(index=False))


# ============================================================
# LJUNG-BOX TEST
# ============================================================

print("\n[4] LJUNG-BOX TEST")

ljung_box = acorr_ljungbox(
    residuals,
    lags=[7, 14, 21],
    return_df=True,
)

print(ljung_box)

# p-value below 0.05 suggests remaining autocorrelation.
# This does not automatically mean the model is unusable.


# ============================================================
# OUT-OF-SAMPLE FORECAST ERRORS
# ============================================================

print("\n[5] OUT-OF-SAMPLE FORECAST ERRORS")

predictions = pd.read_csv(
    PREDICTIONS_PATH,
    parse_dates=["date"],
)

predictions = predictions.sort_values("date").reset_index(drop=True)

forecast_col = "hw_additive_trend"

if forecast_col not in predictions.columns:
    raise ValueError(
        f"Column '{forecast_col}' not found in predictions file."
    )

actual = predictions["actual"].astype(float)
forecast = predictions[forecast_col].astype(float)

errors = actual - forecast

out_sample_summary = pd.DataFrame(
    [{
        "observations": len(errors),
        "mae": np.abs(errors).mean(),
        "rmse": np.sqrt(np.mean(errors ** 2)),
        "wape_percent": (
            np.abs(errors).sum() / np.abs(actual).sum() * 100
        ),
        "mean_error_bias": errors.mean(),
        "negative_forecasts": int((forecast < 0).sum()),
    }]
)

print(out_sample_summary.to_string(index=False))


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n[6] SAVING RESULTS")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

residual_summary.to_csv(
    OUTPUT_DIR / "in_sample_residual_summary.csv",
    index=False,
)

ljung_box.to_csv(
    OUTPUT_DIR / "ljung_box_test.csv",
)

out_sample_summary.to_csv(
    OUTPUT_DIR / "out_of_sample_error_summary.csv",
    index=False,
)

residual_df = pd.DataFrame({
    "date": df.loc[y_train.index, "date"].values,
    "actual": y_train.values,
    "fitted": fitted_values.values,
    "residual": residuals.values,
})

residual_df.to_csv(
    OUTPUT_DIR / "in_sample_residuals.csv",
    index=False,
)

forecast_error_df = predictions[["date", "actual", forecast_col]].copy()
forecast_error_df["forecast_error"] = errors.values

forecast_error_df.to_csv(
    OUTPUT_DIR / "out_of_sample_forecast_errors.csv",
    index=False,
)


# ============================================================
# VISUALIZATION
# ============================================================

print("\n[7] GENERATING PLOTS")

# Plot 1: Actual vs fitted values
plt.figure(figsize=(14, 5))
plt.plot(
    residual_df["date"],
    residual_df["actual"],
    label="Actual",
)
plt.plot(
    residual_df["date"],
    residual_df["fitted"],
    label="Fitted",
    alpha=0.8,
)
plt.title("Holt-Winters Additive Trend: Training Fit")
plt.xlabel("Date")
plt.ylabel("Net Product Revenue")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_fit.png", dpi=150)
plt.close()


# Plot 2: In-sample residuals over time
plt.figure(figsize=(14, 5))
plt.plot(
    residual_df["date"],
    residual_df["residual"],
)
plt.axhline(0, linestyle="--")
plt.title("In-Sample Residuals Over Time")
plt.xlabel("Date")
plt.ylabel("Residual")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "residuals_over_time.png", dpi=150)
plt.close()


# Plot 3: Residual distribution
plt.figure(figsize=(8, 5))
plt.hist(residuals, bins=30)
plt.title("In-Sample Residual Distribution")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "residual_distribution.png", dpi=150)
plt.close()


# Plot 4: Residual ACF
fig, ax = plt.subplots(figsize=(10, 5))
plot_acf(
    residuals,
    lags=35,
    zero=False,
    ax=ax,
)
ax.set_title("In-Sample Residual Autocorrelation")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "residual_acf.png", dpi=150)
plt.close()


# Plot 5: Actual vs forecast on test set
plt.figure(figsize=(14, 5))
plt.plot(
    predictions["date"],
    actual,
    label="Actual",
)
plt.plot(
    predictions["date"],
    forecast,
    label="HW Additive Trend Forecast",
)
plt.title("Holt-Winters Additive Trend: Test Forecast")
plt.xlabel("Date")
plt.ylabel("Net Product Revenue")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "test_forecast.png", dpi=150)
plt.close()


print("\nResidual analysis completed.")
print(f"Output directory: {OUTPUT_DIR}")
