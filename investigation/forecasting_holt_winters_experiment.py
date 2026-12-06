
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import ExponentialSmoothing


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

FORECASTING_DIR = (
    BASE_DIR
    / "reports"
    / "ai_ml"
    / "forecasting"
)

OUTPUT_DIR = FORECASTING_DIR / "holt_winters"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "net_product_revenue"

TEST_SIZE = 0.20
SEASONAL_PERIOD = 7

BASELINE_METRICS_PATH = (
    FORECASTING_DIR / "baseline_metrics.csv"
)


# =====================================================
# 2. LOAD AND VALIDATE DATA
# =====================================================

print("[1] LOADING DATA")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = (
    df
    .sort_values("date")
    .reset_index(drop=True)
)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

if df[TARGET].isna().any():
    raise ValueError("Missing target values detected.")

if (df[TARGET] < 0).any():
    raise ValueError("Negative target values detected.")

expected_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D"
)

if not pd.DatetimeIndex(df["date"]).equals(expected_dates):
    raise ValueError("Missing or irregular dates detected.")

print("Observations:", len(df))
print("Target:", TARGET)


# =====================================================
# 3. CHRONOLOGICAL SPLIT
# =====================================================

print("\n[2] CHRONOLOGICAL SPLIT")

split_index = int(len(df) * (1 - TEST_SIZE))

train = df.iloc[:split_index].copy()
test = df.iloc[split_index:].copy()

y_train = (
    train
    .set_index("date")[TARGET]
    .astype(float)
)

y_test = test[TARGET].astype(float).reset_index(drop=True)

print("Training observations:", len(train))
print("Testing observations:", len(test))

print("Train end:", train["date"].max())
print("Test start:", test["date"].min())


# =====================================================
# 4. EVALUATION METRICS
# =====================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted lengths do not match."
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Prediction contains invalid numeric values."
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


# =====================================================
# 5. DEFINE HOLT-WINTERS MODELS
# =====================================================

print("\n[3] DEFINING HOLT-WINTERS MODELS")

model_configs = {
    "hw_seasonal": {
        "trend": None,
        "damped_trend": False,
    },

    "hw_additive_trend": {
        "trend": "add",
        "damped_trend": False,
    },

    "hw_damped_trend": {
        "trend": "add",
        "damped_trend": True,
    },
}


# =====================================================
# 6. FIT AND FORECAST
# =====================================================

print("\n[4] FITTING MODELS")

results = []
prediction_data = {
    "date": test["date"].reset_index(drop=True),
    "actual": y_test,
}

fit_parameters = []

for model_name, config in model_configs.items():

    print(f"\nRunning: {model_name}")

    try:

        model = ExponentialSmoothing(
            y_train,
            trend=config["trend"],
            damped_trend=config["damped_trend"],
            seasonal="add",
            seasonal_periods=SEASONAL_PERIOD,
            initialization_method="estimated",
        )

        with warnings.catch_warnings(record=True) as caught_warnings:

            warnings.simplefilter("always")

            fitted_model = model.fit(
                optimized=True
            )

        forecast = fitted_model.forecast(
            steps=len(y_test)
        )

        predicted = np.asarray(
            forecast,
            dtype=float
        )

        metrics = calculate_metrics(
            y_test,
            predicted
        )

        results.append({
            "model": model_name,
            "status": "success",
            **metrics,
        })

        prediction_data[model_name] = predicted

        fit_parameters.append({
            "model": model_name,
            "smoothing_level": fitted_model.params.get(
                "smoothing_level"
            ),
            "smoothing_trend": fitted_model.params.get(
                "smoothing_trend"
            ),
            "smoothing_seasonal": fitted_model.params.get(
                "smoothing_seasonal"
            ),
            "damping_trend": fitted_model.params.get(
                "damping_trend"
            ),
            "initial_level": fitted_model.params.get(
                "initial_level"
            ),
            "initial_trend": fitted_model.params.get(
                "initial_trend"
            ),
            "aic": fitted_model.aic,
            "bic": fitted_model.bic,
        })

        print("MAE:", round(metrics["MAE"], 3))
        print("RMSE:", round(metrics["RMSE"], 3))
        print("WAPE:", round(metrics["WAPE"], 3))

        if caught_warnings:
            print(
                "Warnings:",
                len(caught_warnings)
            )

            for warning in caught_warnings:
                print(
                    " -",
                    str(warning.message)
                )

    except Exception as error:

        print("FAILED:", str(error))

        results.append({
            "model": model_name,
            "status": "failed",
            "MAE": np.nan,
            "RMSE": np.nan,
            "WAPE": np.nan,
        })


# =====================================================
# 7. SAVE HOLT-WINTERS RESULTS
# =====================================================

print("\n[5] SAVING RESULTS")

results_df = pd.DataFrame(results)

successful_results = results_df[
    results_df["status"] == "success"
].copy()

if successful_results.empty:
    raise RuntimeError(
        "All Holt-Winters models failed."
    )

successful_results = (
    successful_results
    .sort_values("WAPE")
    .reset_index(drop=True)
)

metrics_path = OUTPUT_DIR / "holt_winters_metrics.csv"

results_df.to_csv(
    metrics_path,
    index=False
)

predictions_df = pd.DataFrame(prediction_data)

predictions_path = OUTPUT_DIR / "holt_winters_predictions.csv"

predictions_df.to_csv(
    predictions_path,
    index=False
)

parameters_df = pd.DataFrame(fit_parameters)

parameters_path = OUTPUT_DIR / "holt_winters_parameters.csv"

parameters_df.to_csv(
    parameters_path,
    index=False
)


# =====================================================
# 8. COMPARE AGAINST BASELINES
# =====================================================

print("\n[6] COMPARING AGAINST BASELINES")

if not BASELINE_METRICS_PATH.exists():

    raise FileNotFoundError(
        f"Baseline metrics not found: {BASELINE_METRICS_PATH}"
    )

baseline_df = pd.read_csv(BASELINE_METRICS_PATH)

baseline_df["status"] = "success"

comparison_df = pd.concat(
    [
        baseline_df[
            ["model", "status", "MAE", "RMSE", "WAPE"]
        ],
        successful_results[
            ["model", "status", "MAE", "RMSE", "WAPE"]
        ],
    ],
    ignore_index=True
)

comparison_df = (
    comparison_df
    .sort_values("WAPE")
    .reset_index(drop=True)
)

comparison_path = OUTPUT_DIR / "model_comparison.csv"

comparison_df.to_csv(
    comparison_path,
    index=False
)


# =====================================================
# 9. DISPLAY RESULTS
# =====================================================

print("\nHOLT-WINTERS RESULTS")

print(
    results_df[
        ["model", "status", "MAE", "RMSE", "WAPE"]
    ]
    .round(3)
    .to_string(index=False)
)

print("\nMODEL COMPARISON")

print(
    comparison_df.round(3).to_string(index=False)
)

best_model = comparison_df.iloc[0]

print("\nBEST MODEL:", best_model["model"])
print("BEST WAPE:", round(best_model["WAPE"], 3), "%")

print("\nOUTPUT FILES")

print("Metrics:", metrics_path)
print("Predictions:", predictions_path)
print("Parameters:", parameters_path)
print("Comparison:", comparison_path)

print("\nDONE.")
