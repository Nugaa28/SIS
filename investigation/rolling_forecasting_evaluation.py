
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

MIN_TRAINING_DAYS = 180
FORECAST_HORIZON = 7
ROLLING_STEP = 7
SEASONAL_PERIOD = 7

REPORT_DIR = PROJECT_ROOT / "reports"

PREDICTIONS_PATH = (
    REPORT_DIR / "rolling_forecasting_predictions.csv"
)

METRICS_PATH = (
    REPORT_DIR / "rolling_forecasting_metrics.csv"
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
# BASELINE: SEASONAL NAIVE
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
# HOLT-WINTERS
# ============================================================

def holt_winters_forecast(
    train,
    horizon,
    damped_trend=False,
):

    model = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=damped_trend,
        seasonal="add",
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

    return np.maximum(
        predictions,
        0.0,
    )


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 70)
    print("ROLLING-ORIGIN FORECASTING EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\n[1] LOADING DATA")

    series = load_daily_sales()

    print("Total observations:", len(series))
    print("Start:", series.index.min())
    print("End:", series.index.max())

    if len(series) < MIN_TRAINING_DAYS + FORECAST_HORIZON:
        raise ValueError(
            "Insufficient observations for rolling evaluation."
        )

    # --------------------------------------------------------
    # 2. GENERATE ROLLING ORIGINS
    # --------------------------------------------------------

    print("\n[2] GENERATING ROLLING ORIGINS")

    origins = list(
        range(
            MIN_TRAINING_DAYS,
            len(series) - FORECAST_HORIZON + 1,
            ROLLING_STEP,
        )
    )

    print("Number of evaluation windows:", len(origins))
    print("Forecast horizon:", FORECAST_HORIZON, "days")
    print("Rolling step:", ROLLING_STEP, "days")

    all_predictions = []

    # --------------------------------------------------------
    # 3. RUN EACH WINDOW
    # --------------------------------------------------------

    print("\n[3] RUNNING ROLLING EVALUATION")

    for window_number, origin in enumerate(origins, start=1):

        train = series.iloc[:origin]

        test = series.iloc[
            origin:origin + FORECAST_HORIZON
        ]

        actual = test.to_numpy(dtype=float)

        print(
            f"\nWindow {window_number}/{len(origins)}"
        )

        print(
            "Training:",
            train.index.min().date(),
            "to",
            train.index.max().date(),
        )

        print(
            "Testing:",
            test.index.min().date(),
            "to",
            test.index.max().date(),
        )

        # Seasonal Naive
        seasonal_predictions = seasonal_naive_forecast(
            train,
            FORECAST_HORIZON,
        )

        # Holt-Winters Additive Trend
        hw_add_predictions = holt_winters_forecast(
            train,
            FORECAST_HORIZON,
            damped_trend=False,
        )

        # Holt-Winters Damped Trend
        hw_damped_predictions = holt_winters_forecast(
            train,
            FORECAST_HORIZON,
            damped_trend=True,
        )

        prediction_sets = {
            "Seasonal Naive": seasonal_predictions,
            "HW Additive Trend": hw_add_predictions,
            "HW Damped Trend": hw_damped_predictions,
        }

        # Store predictions per date and model
        for model_name, predictions in prediction_sets.items():

            for date, actual_value, predicted_value in zip(
                test.index,
                actual,
                predictions,
            ):

                all_predictions.append({
                    "window": window_number,
                    "date": date,
                    "model": model_name,
                    "actual": actual_value,
                    "predicted": float(predicted_value),
                    "absolute_error": abs(
                        actual_value - predicted_value
                    ),
                })

    # --------------------------------------------------------
    # 4. AGGREGATE RESULTS
    # --------------------------------------------------------

    print("\n[4] AGGREGATING RESULTS")

    predictions_df = pd.DataFrame(
        all_predictions
    )

    results = []

    for model_name, group in predictions_df.groupby("model"):

        metrics = calculate_metrics(
            group["actual"],
            group["predicted"],
        )

        results.append({
            "Model": model_name,
            "Evaluation Windows": group["window"].nunique(),
            "Forecasted Observations": len(group),
            **metrics,
        })

    metrics_df = pd.DataFrame(results)

    metrics_df = metrics_df.sort_values(
        "MAE",
        ascending=True,
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 5. SAVE REPORTS
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    metrics_df.to_csv(
        METRICS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 6. DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ROLLING-ORIGIN EVALUATION RESULTS")
    print("=" * 70)

    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    print("\n[5] REPORTS SAVED")

    print("Predictions:", PREDICTIONS_PATH)
    print("Metrics:", METRICS_PATH)

    print("\nDONE.")


if __name__ == "__main__":
    main()
