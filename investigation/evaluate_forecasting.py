
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from src.ai.forecasting.data_loader import load_daily_sales
from src.ai.forecasting.model import (
    train_forecasting_model,
    generate_forecast,
)


# ============================================================
# CONFIGURATION
# ============================================================

HOLDOUT_DAYS = 28
SEASONAL_PERIOD = 7

REPORT_DIR = PROJECT_ROOT / "reports"

PREDICTION_PATH = (
    REPORT_DIR / "forecasting_evaluation_predictions.csv"
)

METRICS_PATH = (
    REPORT_DIR / "forecasting_evaluation_metrics.csv"
)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    denominator = np.abs(actual) + np.abs(predicted)

    smape_values = np.divide(
        200 * np.abs(errors),
        denominator,
        out=np.zeros_like(errors),
        where=denominator != 0,
    )

    smape = np.mean(smape_values)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "sMAPE (%)": smape,
    }


# ============================================================
# BASELINE MODELS
# ============================================================

def naive_forecast(train, horizon):
    """
    Predict every future observation using the last
    observed training value.
    """

    last_value = float(train.iloc[-1])

    return np.full(
        horizon,
        last_value,
        dtype=float,
    )


def seasonal_naive_forecast(train, horizon):
    """
    Repeat the last observed seasonal cycle.
    Seasonal period = 7 days.
    """

    if len(train) < SEASONAL_PERIOD:
        raise ValueError(
            "Insufficient training data for seasonal naive."
        )

    last_season = train.iloc[
        -SEASONAL_PERIOD:
    ].to_numpy(dtype=float)

    repeats = int(
        np.ceil(horizon / SEASONAL_PERIOD)
    )

    predictions = np.tile(
        last_season,
        repeats,
    )

    return predictions[:horizon]


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("FORECASTING MODEL EVALUATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\n[1] LOADING DATA")

    series = load_daily_sales()

    print("Total observations:", len(series))
    print(
        "Full period:",
        series.index.min(),
        "to",
        series.index.max(),
    )

    if len(series) <= HOLDOUT_DAYS:
        raise ValueError(
            "Dataset is too short for the selected holdout period."
        )

    # --------------------------------------------------------
    # 2. TEMPORAL TRAIN-TEST SPLIT
    # --------------------------------------------------------

    print("\n[2] TEMPORAL TRAIN-TEST SPLIT")

    train = series.iloc[:-HOLDOUT_DAYS]
    test = series.iloc[-HOLDOUT_DAYS:]

    print("Training observations:", len(train))
    print(
        "Training period:",
        train.index.min(),
        "to",
        train.index.max(),
    )

    print("Testing observations:", len(test))
    print(
        "Testing period:",
        test.index.min(),
        "to",
        test.index.max(),
    )

    horizon = len(test)

    # --------------------------------------------------------
    # 3. TRAIN HOLT-WINTERS
    # --------------------------------------------------------

    print("\n[3] TRAINING HOLT-WINTERS")

    fitted_model = train_forecasting_model(train)

    hw_predictions = generate_forecast(
        fitted_model=fitted_model,
        horizon=horizon,
    )

    print("Holt-Winters training completed.")

    # --------------------------------------------------------
    # 4. GENERATE BASELINE PREDICTIONS
    # --------------------------------------------------------

    print("\n[4] GENERATING BASELINE PREDICTIONS")

    naive_predictions = naive_forecast(
        train,
        horizon,
    )

    seasonal_predictions = seasonal_naive_forecast(
        train,
        horizon,
    )

    # --------------------------------------------------------
    # 5. CALCULATE METRICS
    # --------------------------------------------------------

    print("\n[5] CALCULATING EVALUATION METRICS")

    actual = test.to_numpy(dtype=float)

    prediction_sets = {
        "Holt-Winters": hw_predictions,
        "Naive": naive_predictions,
        "Seasonal Naive": seasonal_predictions,
    }

    metrics = []

    for model_name, predictions in prediction_sets.items():

        result = calculate_metrics(
            actual,
            predictions,
        )

        metrics.append({
            "Model": model_name,
            **result,
        })

    metrics_df = pd.DataFrame(metrics)

    # --------------------------------------------------------
    # 6. CALCULATE IMPROVEMENT
    # --------------------------------------------------------

    seasonal_mae = metrics_df.loc[
        metrics_df["Model"] == "Seasonal Naive",
        "MAE",
    ].iloc[0]

    hw_mae = metrics_df.loc[
        metrics_df["Model"] == "Holt-Winters",
        "MAE",
    ].iloc[0]

    if seasonal_mae > 0:

        mae_improvement = (
            (seasonal_mae - hw_mae) / seasonal_mae
        ) * 100

    else:
        mae_improvement = np.nan

    metrics_df[
        "MAE Improvement vs Seasonal Naive (%)"
    ] = np.nan

    metrics_df.loc[
        metrics_df["Model"] == "Holt-Winters",
        "MAE Improvement vs Seasonal Naive (%)",
    ] = mae_improvement

    # --------------------------------------------------------
    # 7. SAVE DAILY PREDICTIONS
    # --------------------------------------------------------

    predictions_df = pd.DataFrame({
        "date": test.index,
        "actual": actual,
        "holt_winters": hw_predictions,
        "naive": naive_predictions,
        "seasonal_naive": seasonal_predictions,
    })

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_df.to_csv(
        PREDICTION_PATH,
        index=False,
    )

    metrics_df.to_csv(
        METRICS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 8. DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EVALUATION RESULTS")
    print("=" * 65)

    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    print("\nMAE improvement vs Seasonal Naive:")

    if np.isnan(mae_improvement):

        print(
            "Cannot calculate because baseline MAE is zero."
        )

    else:

        print(
            f"{mae_improvement:.2f}%"
        )

    # --------------------------------------------------------
    # 9. SAVE REPORTS
    # --------------------------------------------------------

    print("\n[6] SAVED REPORTS")

    print("Predictions:", PREDICTION_PATH)
    print("Metrics:", METRICS_PATH)

    print("\nDONE.")


if __name__ == "__main__":
    main()
