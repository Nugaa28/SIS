
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.ai.forecasting.data_loader import load_daily_sales


# ============================================================
# CONFIGURATION
# ============================================================

HOLDOUT_DAYS = 28
SEASONAL_PERIOD = 7

REPORT_DIR = PROJECT_ROOT / "reports"

RESULT_PATH = (
    REPORT_DIR / "forecasting_model_comparison.csv"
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

    return {
        "MAE": mae,
        "RMSE": rmse,
        "sMAPE (%)": np.mean(smape_values),
    }


# ============================================================
# BASELINE
# ============================================================

def seasonal_naive_forecast(train, horizon):
    last_season = train.iloc[
        -SEASONAL_PERIOD:
    ].to_numpy(dtype=float)

    repeats = int(
        np.ceil(horizon / SEASONAL_PERIOD)
    )

    return np.tile(
        last_season,
        repeats,
    )[:horizon]


# ============================================================
# HOLT-WINTERS EXPERIMENTS
# ============================================================

def train_and_forecast(
    train,
    horizon,
    trend,
    seasonal,
    damped_trend,
):
    model = ExponentialSmoothing(
        train,
        trend=trend,
        damped_trend=damped_trend,
        seasonal=seasonal,
        seasonal_periods=SEASONAL_PERIOD,
        initialization_method="estimated",
    )

    fitted_model = model.fit(
        optimized=True
    )

    predictions = np.asarray(
        fitted_model.forecast(horizon),
        dtype=float,
    )

    predictions = np.maximum(
        predictions,
        0.0,
    )

    return predictions


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FORECASTING MODEL COMPARISON")
    print("=" * 70)

    # 1. Load data
    print("\n[1] LOADING DATA")

    series = load_daily_sales()

    train = series.iloc[:-HOLDOUT_DAYS]
    test = series.iloc[-HOLDOUT_DAYS:]

    actual = test.to_numpy(dtype=float)
    horizon = len(test)

    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Testing period:", test.index.min(), "to", test.index.max())

    # 2. Define experiments
    experiments = [
        {
            "name": "HW-1 Additive Trend",
            "trend": "add",
            "seasonal": "add",
            "damped_trend": False,
        },
        {
            "name": "HW-2 No Trend",
            "trend": None,
            "seasonal": "add",
            "damped_trend": False,
        },
        {
            "name": "HW-3 Damped Trend",
            "trend": "add",
            "seasonal": "add",
            "damped_trend": True,
        },
    ]

    results = []
    predictions_data = {
        "date": test.index,
        "actual": actual,
    }

    # 3. Seasonal naive baseline
    print("\n[2] SEASONAL NAIVE BASELINE")

    baseline_predictions = seasonal_naive_forecast(
        train,
        horizon,
    )

    baseline_metrics = calculate_metrics(
        actual,
        baseline_predictions,
    )

    results.append({
        "Model": "Seasonal Naive",
        **baseline_metrics,
    })

    predictions_data[
        "seasonal_naive"
    ] = baseline_predictions

    # 4. Run experiments
    print("\n[3] RUNNING HOLT-WINTERS EXPERIMENTS")

    for experiment in experiments:

        print("\nTesting:", experiment["name"])

        try:
            predictions = train_and_forecast(
                train=train,
                horizon=horizon,
                trend=experiment["trend"],
                seasonal=experiment["seasonal"],
                damped_trend=experiment["damped_trend"],
            )

            metrics = calculate_metrics(
                actual,
                predictions,
            )

            results.append({
                "Model": experiment["name"],
                **metrics,
            })

            predictions_data[
                experiment["name"]
            ] = predictions

            print("MAE:", round(metrics["MAE"], 4))
            print("RMSE:", round(metrics["RMSE"], 4))
            print("sMAPE:", round(metrics["sMAPE (%)"], 4))

        except Exception as error:

            print(
                "Experiment failed:",
                experiment["name"],
                "|",
                str(error),
            )

    # 5. Compare results
    print("\n" + "=" * 70)
    print("MODEL COMPARISON RESULTS")
    print("=" * 70)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="MAE",
        ascending=True,
    ).reset_index(drop=True)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    # 6. Save reports
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        RESULT_PATH,
        index=False,
    )

    predictions_df = pd.DataFrame(
        predictions_data
    )

    predictions_df.to_csv(
        REPORT_DIR / "forecasting_model_comparison_predictions.csv",
        index=False,
    )

    print("\n[4] REPORTS SAVED")
    print("Metrics:", RESULT_PATH)
    print(
        "Predictions:",
        REPORT_DIR / "forecasting_model_comparison_predictions.csv",
    )

    print("\nDONE.")


if __name__ == "__main__":
    main()
