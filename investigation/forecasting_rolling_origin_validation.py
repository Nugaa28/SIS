
from pathlib import Path

import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/processed/daily_product_sales.csv")

OUTPUT_DIR = Path(
    "reports/ai_ml/forecasting/rolling_origin"
)

TARGET = "net_product_revenue"

TEST_RATIO = 0.20

INITIAL_TRAIN_SIZE = 180
FORECAST_HORIZON = 28
STEP_SIZE = 28

SEASONAL_PERIOD = 7


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    denominator = np.abs(actual).sum()

    if denominator == 0:
        wape = np.nan
    else:
        wape = (
            np.abs(errors).sum()
            / denominator
            * 100
        )

    bias = np.mean(errors)

    return {
        "mae": mae,
        "rmse": rmse,
        "wape_percent": wape,
        "mean_error_bias": bias,
        "negative_forecasts": int((predicted < 0).sum()),
    }


# ============================================================
# SEASONAL NAIVE FORECAST
# ============================================================

def seasonal_naive_forecast(
    train_values,
    horizon,
    seasonal_period=7,
):

    last_season = np.asarray(
        train_values[-seasonal_period:],
        dtype=float,
    )

    repetitions = int(
        np.ceil(horizon / seasonal_period)
    )

    forecast = np.tile(
        last_season,
        repetitions,
    )[:horizon]

    return forecast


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
    raise ValueError(
        "Target contains missing values after daily frequency conversion."
    )

split_idx = int(len(y) * (1 - TEST_RATIO))

# Only use the original training period for validation.
validation_data = y.iloc[:split_idx]

print(f"Total observations       : {len(y)}")
print(f"Training pool            : {len(validation_data)}")
print(f"Untouched test observations: {len(y) - split_idx}")

print(
    f"Training pool period     : "
    f"{validation_data.index.min().date()} "
    f"to {validation_data.index.max().date()}"
)


# ============================================================
# VALIDATION CONFIGURATION
# ============================================================

if INITIAL_TRAIN_SIZE + FORECAST_HORIZON > len(validation_data):
    raise ValueError(
        "Initial training size and forecast horizon exceed available data."
    )

fold_starts = range(
    INITIAL_TRAIN_SIZE,
    len(validation_data) - FORECAST_HORIZON + 1,
    STEP_SIZE,
)

fold_metrics = []
all_predictions = []

print("\n[2] STARTING ROLLING-ORIGIN VALIDATION")


# ============================================================
# RUN FOLDS
# ============================================================

for fold_number, fold_start in enumerate(fold_starts, start=1):

    print(f"\n--- FOLD {fold_number} ---")

    train = validation_data.iloc[:fold_start]

    test = validation_data.iloc[
        fold_start:fold_start + FORECAST_HORIZON
    ]

    train_values = train.to_numpy(dtype=float)
    actual = test.to_numpy(dtype=float)

    print(f"Train observations : {len(train)}")
    print(f"Test observations  : {len(test)}")

    print(
        f"Train period       : "
        f"{train.index.min().date()} "
        f"to {train.index.max().date()}"
    )

    print(
        f"Test period        : "
        f"{test.index.min().date()} "
        f"to {test.index.max().date()}"
    )


    # --------------------------------------------------------
    # MODEL 1: SEASONAL NAIVE 7
    # --------------------------------------------------------

    seasonal_naive_pred = seasonal_naive_forecast(
        train_values,
        FORECAST_HORIZON,
        SEASONAL_PERIOD,
    )


    # --------------------------------------------------------
    # MODEL 2: HOLT-WINTERS ADDITIVE TREND
    # --------------------------------------------------------

    hw_model = ExponentialSmoothing(
        train,
        trend="add",
        seasonal="add",
        seasonal_periods=SEASONAL_PERIOD,
        damped_trend=False,
        initialization_method="estimated",
    )

    hw_fitted = hw_model.fit(
        optimized=True,
    )

    hw_pred = np.asarray(
        hw_fitted.forecast(FORECAST_HORIZON),
        dtype=float,
    )


    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    model_predictions = {
        "seasonal_naive_7": seasonal_naive_pred,
        "hw_additive_trend": hw_pred,
    }

    for model_name, predicted in model_predictions.items():

        metrics = calculate_metrics(
            actual,
            predicted,
        )

        fold_metrics.append({
            "fold": fold_number,
            "model": model_name,
            "train_size": len(train),
            "test_size": len(test),
            "train_start": train.index.min(),
            "train_end": train.index.max(),
            "test_start": test.index.min(),
            "test_end": test.index.max(),
            **metrics,
        })

        for i in range(len(test)):

            all_predictions.append({
                "fold": fold_number,
                "date": test.index[i],
                "model": model_name,
                "actual": actual[i],
                "predicted": predicted[i],
                "error": actual[i] - predicted[i],
            })

        print(
            f"{model_name}: "
            f"MAE={metrics['mae']:.2f}, "
            f"RMSE={metrics['rmse']:.2f}, "
            f"WAPE={metrics['wape_percent']:.3f}%"
        )


# ============================================================
# BUILD RESULTS
# ============================================================

print("\n[3] BUILDING VALIDATION RESULTS")

fold_metrics_df = pd.DataFrame(fold_metrics)

predictions_df = pd.DataFrame(all_predictions)


# ============================================================
# AGGREGATED METRICS
# ============================================================

print("\n[4] CALCULATING AGGREGATED METRICS")

aggregate_metrics = []

for model_name, group in predictions_df.groupby("model"):

    metrics = calculate_metrics(
        group["actual"],
        group["predicted"],
    )

    aggregate_metrics.append({
        "model": model_name,
        "folds": group["fold"].nunique(),
        "total_predictions": len(group),
        **metrics,
    })

aggregate_metrics_df = pd.DataFrame(
    aggregate_metrics
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n[5] FOLD RESULTS")

print(
    fold_metrics_df[
        [
            "fold",
            "model",
            "train_size",
            "mae",
            "rmse",
            "wape_percent",
            "mean_error_bias",
        ]
    ].to_string(index=False)
)

print("\n[6] AGGREGATED RESULTS")

print(
    aggregate_metrics_df.to_string(index=False)
)


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n[7] SAVING RESULTS")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

fold_metrics_df.to_csv(
    OUTPUT_DIR / "fold_metrics.csv",
    index=False,
)

aggregate_metrics_df.to_csv(
    OUTPUT_DIR / "aggregate_metrics.csv",
    index=False,
)

predictions_df.to_csv(
    OUTPUT_DIR / "rolling_origin_predictions.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n[8] VALIDATION SUMMARY")

best_model = aggregate_metrics_df.sort_values(
    "wape_percent"
).iloc[0]

print(f"Best model by pooled WAPE : {best_model['model']}")
print(f"Pooled WAPE               : {best_model['wape_percent']:.3f}%")
print(f"Pooled MAE                : {best_model['mae']:.2f}")
print(f"Pooled RMSE               : {best_model['rmse']:.2f}")

print("\nRolling-origin validation completed.")
print(f"Output directory: {OUTPUT_DIR}")
