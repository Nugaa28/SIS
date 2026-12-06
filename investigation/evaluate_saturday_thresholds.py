
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "rolling_hybrid_predictions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "saturday_threshold_sensitivity.csv"
)

THRESHOLDS = [0.95, 0.97, 0.98, 0.99, 1.00]


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = actual - predicted

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    denominator = np.abs(actual) + np.abs(predicted)

    smape_values = np.divide(
        2 * np.abs(error),
        denominator,
        out=np.zeros_like(error),
        where=denominator != 0,
    )

    smape = np.mean(smape_values) * 100

    return mae, rmse, smape


def main():
    print("\n[1] LOADING ROLLING PREDICTIONS")

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "model",
        "date",
        "actual",
        "predicted",
        "saturday_zero_rate",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Gunakan prediksi HW Additive sebagai baseline.
    df = df[df["model"] == "HW Additive"].copy()

    if df.empty:
        raise ValueError("HW Additive predictions not found.")

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    df["actual"] = pd.to_numeric(
        df["actual"], errors="raise"
    )

    df["predicted"] = pd.to_numeric(
        df["predicted"], errors="raise"
    )

    df["saturday_zero_rate"] = pd.to_numeric(
        df["saturday_zero_rate"], errors="raise"
    )

    is_saturday = df["date"].dt.day_of_week == 5

    print(f"Prediction rows: {len(df)}")
    print(f"Saturday rows: {is_saturday.sum()}")

    print("\n[2] EVALUATING THRESHOLDS")

    results = []

    # Baseline tanpa Saturday adjustment.
    configurations = [("Baseline HW Additive", None)]

    configurations.extend([
        (f"Hybrid {threshold:.0%}", threshold)
        for threshold in THRESHOLDS
    ])

    for name, threshold in configurations:
        forecast = df["predicted"].copy()

        adjusted_mask = pd.Series(
            False, index=df.index
        )

        if threshold is not None:
            adjusted_mask = (
                is_saturday
                & (df["saturday_zero_rate"] >= threshold)
            )

            forecast.loc[adjusted_mask] = 0.0

        mae, rmse, smape = calculate_metrics(
            df["actual"],
            forecast,
        )

        results.append({
            "configuration": name,
            "threshold": threshold,
            "mae": mae,
            "rmse": rmse,
            "smape": smape,
            "adjusted_saturday_rows": int(
                adjusted_mask.sum()
            ),
            "total_saturday_rows": int(
                is_saturday.sum()
            ),
            "adjustment_rate": (
                adjusted_mask.sum() / is_saturday.sum()
                if is_saturday.sum() > 0
                else 0
            ),
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n[3] RESULTS")

    print(
        result_df.to_string(
            index=False,
            float_format=lambda x: f"{x:,.4f}",
        )
    )

    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
