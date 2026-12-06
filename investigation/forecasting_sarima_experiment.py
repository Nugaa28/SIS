
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning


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

OUTPUT_DIR = FORECASTING_DIR / "sarima"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "net_product_revenue"

TEST_SIZE = 0.20
SEASONAL_PERIOD = 7

BASELINE_PATH = FORECASTING_DIR / "baseline_metrics.csv"

HOLT_WINTERS_PATH = (
    FORECASTING_DIR
    / "holt_winters"
    / "holt_winters_metrics.csv"
)


# =====================================================
# 2. DEFINE SARIMA CANDIDATES
# =====================================================

CANDIDATES = [
    {
        "order": (0, 0, 0),
        "seasonal_order": (1, 0, 0, 7),
    },
    {
        "order": (0, 0, 0),
        "seasonal_order": (0, 0, 1, 7),
    },
    {
        "order": (1, 0, 0),
        "seasonal_order": (1, 0, 0, 7),
    },
    {
        "order": (1, 0, 0),
        "seasonal_order": (0, 0, 1, 7),
    },
    {
        "order": (0, 0, 1),
        "seasonal_order": (1, 0, 0, 7),
    },
    {
        "order": (0, 0, 1),
        "seasonal_order": (0, 0, 1, 7),
    },
    {
        "order": (1, 0, 1),
        "seasonal_order": (1, 0, 0, 7),
    },
    {
        "order": (1, 0, 1),
        "seasonal_order": (0, 0, 1, 7),
    },
    {
        "order": (2, 0, 1),
        "seasonal_order": (1, 0, 0, 7),
    },
    {
        "order": (1, 0, 2),
        "seasonal_order": (0, 0, 1, 7),
    },
]


# =====================================================
# 3. LOAD AND VALIDATE DATA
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
# 4. CHRONOLOGICAL SPLIT
# =====================================================

print("\n[2] CHRONOLOGICAL SPLIT")

split_index = int(len(df) * (1 - TEST_SIZE))

train = df.iloc[:split_index].copy()
test = df.iloc[split_index:].copy()

y_train = (
    train
    .set_index("date")[TARGET]
    .astype(float)
    .asfreq("D")
)

y_test = (
    test[TARGET]
    .astype(float)
    .reset_index(drop=True)
)

test_dates = test["date"].reset_index(drop=True)

print("Training observations:", len(y_train))
print("Testing observations:", len(y_test))

print("Train end:", y_train.index.max())
print("Test start:", test_dates.min())


# =====================================================
# 5. EVALUATION METRICS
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
# 6. FIT SARIMA MODELS
# =====================================================

print("\n[3] FITTING SARIMA MODELS")

results = []

prediction_data = {
    "date": test_dates,
    "actual": y_test,
}

parameter_results = []

for index, config in enumerate(CANDIDATES, start=1):

    order = config["order"]
    seasonal_order = config["seasonal_order"]

    model_name = (
        f"SARIMA{order}x{seasonal_order}"
    )

    print(f"\n[{index}/{len(CANDIDATES)}] {model_name}")

    try:

        model = SARIMAX(
            y_train,
            order=order,
            seasonal_order=seasonal_order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            warnings.filterwarnings(
                "ignore",
                category=ConvergenceWarning
            )

            fitted_model = model.fit(
                disp=False,
                maxiter=200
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

        converged = fitted_model.mle_retvals.get(
            "converged",
            None
        )

        results.append({
            "model": model_name,
            "order": str(order),
            "seasonal_order": str(seasonal_order),
            "status": "success",
            "converged": converged,
            "negative_predictions": int(
                np.sum(predicted < 0)
            ),
            **metrics,
        })

        prediction_data[model_name] = predicted

        parameter_results.append({
            "model": model_name,
            "order": str(order),
            "seasonal_order": str(seasonal_order),
            "AIC": fitted_model.aic,
            "BIC": fitted_model.bic,
            "converged": converged,
        })

        print("Converged:", converged)
        print("MAE:", round(metrics["MAE"], 3))
        print("RMSE:", round(metrics["RMSE"], 3))
        print("WAPE:", round(metrics["WAPE"], 3))
        print(
            "Negative predictions:",
            int(np.sum(predicted < 0))
        )

        if caught:
            print("Warnings:", len(caught))

    except Exception as error:

        print("FAILED:", str(error))

        results.append({
            "model": model_name,
            "order": str(order),
            "seasonal_order": str(seasonal_order),
            "status": "failed",
            "converged": False,
            "negative_predictions": np.nan,
            "MAE": np.nan,
            "RMSE": np.nan,
            "WAPE": np.nan,
        })


# =====================================================
# 7. SAVE SARIMA RESULTS
# =====================================================

print("\n[4] SAVING RESULTS")

results_df = pd.DataFrame(results)

successful_results = results_df[
    results_df["status"] == "success"
].copy()

if successful_results.empty:
    raise RuntimeError(
        "All SARIMA models failed."
    )

successful_results = (
    successful_results
    .sort_values("WAPE")
    .reset_index(drop=True)
)

metrics_path = OUTPUT_DIR / "sarima_metrics.csv"

results_df.to_csv(
    metrics_path,
    index=False
)

predictions_df = pd.DataFrame(prediction_data)

predictions_path = OUTPUT_DIR / "sarima_predictions.csv"

predictions_df.to_csv(
    predictions_path,
    index=False
)

parameters_df = pd.DataFrame(parameter_results)

parameters_path = OUTPUT_DIR / "sarima_parameters.csv"

parameters_df.to_csv(
    parameters_path,
    index=False
)


# =====================================================
# 8. COMPARE ALL MODELS
# =====================================================

print("\n[5] COMPARING ALL MODELS")

baseline_df = pd.read_csv(BASELINE_PATH)

holt_winters_df = pd.read_csv(HOLT_WINTERS_PATH)

baseline_df["status"] = "success"

holt_winters_df["status"] = "success"

comparison_columns = [
    "model",
    "status",
    "MAE",
    "RMSE",
    "WAPE",
]

comparison_df = pd.concat(
    [
        baseline_df[comparison_columns],
        holt_winters_df[comparison_columns],
        successful_results[comparison_columns],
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

print("\nSARIMA RESULTS")

print(
    results_df[
        [
            "model",
            "status",
            "converged",
            "MAE",
            "RMSE",
            "WAPE",
            "negative_predictions",
        ]
    ]
    .round(3)
    .to_string(index=False)
)

print("\nALL MODEL COMPARISON")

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
