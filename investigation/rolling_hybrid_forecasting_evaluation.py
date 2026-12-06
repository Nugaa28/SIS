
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
SATURDAY_ZERO_THRESHOLD = 0.95

REPORT_DIR = PROJECT_ROOT / "reports"

PREDICTIONS_PATH = (
    REPORT_DIR / "rolling_hybrid_predictions.csv"
)

METRICS_PATH = (
    REPORT_DIR / "rolling_hybrid_metrics.csv"
)

WEEKDAY_METRICS_PATH = (
    REPORT_DIR / "rolling_hybrid_weekday_metrics.csv"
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
# SATURDAY RULE
# ============================================================

def get_saturday_zero_rate(train):

    saturday_data = train[
        train.index.dayofweek == 5
    ]

    if saturday_data.empty:
        return 0.0

    zero_rate = (
        saturday_data.eq(0).sum()
        / len(saturday_data)
    )

    return float(zero_rate)


def apply_saturday_rule(
    predictions,
    forecast_dates,
    saturday_zero_rate,
):

    adjusted = np.asarray(
        predictions,
        dtype=float,
    ).copy()

    rule_activated = (
        saturday_zero_rate >= SATURDAY_ZERO_THRESHOLD
    )

    if rule_activated:

        saturday_mask = (
            pd.DatetimeIndex(forecast_dates).dayofweek == 5
        )

        adjusted[saturday_mask] = 0.0

    return adjusted, rule_activated


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 70)
    print("ROLLING HYBRID FORECASTING EVALUATION")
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

    origins = range(
        MIN_TRAINING_DAYS,
        len(series) - FORECAST_HORIZON + 1,
        ROLLING_STEP,
    )

    origins = list(origins)

    print("Evaluation windows:", len(origins))
    print("Forecast horizon:", FORECAST_HORIZON)
    print("Rolling step:", ROLLING_STEP)

    all_predictions = []

    # --------------------------------------------------------
    # 3. RUN ROLLING EVALUATION
    # --------------------------------------------------------

    print("\n[3] RUNNING EVALUATION")

    for window_number, origin in enumerate(
        origins,
        start=1,
    ):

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

        # 1. Seasonal Naive
        seasonal_predictions = seasonal_naive_forecast(
            train,
            FORECAST_HORIZON,
        )

        # 2. Holt-Winters Additive
        hw_additive = holt_winters_forecast(
            train,
            FORECAST_HORIZON,
            damped_trend=False,
        )

        # 3. Holt-Winters Damped
        hw_damped = holt_winters_forecast(
            train,
            FORECAST_HORIZON,
            damped_trend=True,
        )

        # 4. Hybrid Saturday Rule
        saturday_zero_rate = get_saturday_zero_rate(
            train
        )

        hybrid_predictions, rule_activated = (
            apply_saturday_rule(
                predictions=hw_additive,
                forecast_dates=test.index,
                saturday_zero_rate=saturday_zero_rate,
            )
        )

        print(
            "Training Saturday zero rate:",
            f"{saturday_zero_rate:.2%}",
        )

        print(
            "Saturday rule activated:",
            rule_activated,
        )

        prediction_sets = {
            "Seasonal Naive": seasonal_predictions,
            "HW Additive": hw_additive,
            "HW Damped": hw_damped,
            "HW Hybrid Saturday": hybrid_predictions,
        }

        # Store predictions
        for model_name, predictions in prediction_sets.items():

            for date, actual_value, predicted_value in zip(
                test.index,
                actual,
                predictions,
            ):

                all_predictions.append({
                    "window": window_number,
                    "date": date,
                    "weekday": date.day_name(),
                    "model": model_name,
                    "actual": actual_value,
                    "predicted": float(predicted_value),
                    "absolute_error": abs(
                        actual_value - predicted_value
                    ),
                    "saturday_zero_rate": saturday_zero_rate,
                    "saturday_rule_activated": rule_activated,
                })

    # --------------------------------------------------------
    # 4. AGGREGATE METRICS
    # --------------------------------------------------------

    print("\n[4] AGGREGATING RESULTS")

    predictions_df = pd.DataFrame(
        all_predictions
    )

    overall_results = []

    for model_name, group in predictions_df.groupby("model"):

        metrics = calculate_metrics(
            group["actual"],
            group["predicted"],
        )

        overall_results.append({
            "Model": model_name,
            "Evaluation Windows": group["window"].nunique(),
            "Forecasted Observations": len(group),
            **metrics,
        })

    metrics_df = pd.DataFrame(
        overall_results
    )

    metrics_df = metrics_df.sort_values(
        "MAE",
        ascending=True,
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 5. WEEKDAY METRICS
    # --------------------------------------------------------

    weekday_results = []

    for (model_name, weekday), group in predictions_df.groupby(
        ["model", "weekday"]
    ):

        metrics = calculate_metrics(
            group["actual"],
            group["predicted"],
        )

        weekday_results.append({
            "Model": model_name,
            "Weekday": weekday,
            "Observations": len(group),
            **metrics,
        })

    weekday_metrics_df = pd.DataFrame(
        weekday_results
    )

    # --------------------------------------------------------
    # 6. SAVE REPORTS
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

    weekday_metrics_df.to_csv(
        WEEKDAY_METRICS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 7. DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("OVERALL MODEL COMPARISON")
    print("=" * 70)

    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    print("\n" + "=" * 70)
    print("WEEKDAY MODEL COMPARISON")
    print("=" * 70)

    print(
        weekday_metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    # --------------------------------------------------------
    # 8. REPORT PATHS
    # --------------------------------------------------------

    print("\n[5] REPORTS SAVED")

    print("Predictions:", PREDICTIONS_PATH)
    print("Overall metrics:", METRICS_PATH)
    print("Weekday metrics:", WEEKDAY_METRICS_PATH)

    print("\nDONE.")


if __name__ == "__main__":
    main()
