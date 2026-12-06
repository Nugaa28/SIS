
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "reports" / "rolling_hybrid_predictions.csv"
OUTPUT = ROOT / "reports" / "saturday_threshold_window_analysis.csv"


def main():
    df = pd.read_csv(INPUT)
    df = df[df["model"] == "HW Additive"].copy()

    df["date"] = pd.to_datetime(df["date"])
    df["actual"] = pd.to_numeric(df["actual"])
    df["predicted"] = pd.to_numeric(df["predicted"])
    df["saturday_zero_rate"] = pd.to_numeric(
        df["saturday_zero_rate"]
    )

    df = df[df["date"].dt.day_of_week == 5].copy()

    df["activate_95"] = df["saturday_zero_rate"] >= 0.95
    df["activate_97"] = df["saturday_zero_rate"] >= 0.97
    df["activate_98"] = df["saturday_zero_rate"] >= 0.98

    df["error_baseline"] = (
        df["actual"] - df["predicted"]
    ).abs()

    df["error_hybrid_95"] = (
        df["actual"] - 0
    ).abs()

    df["error_hybrid_97"] = df.apply(
        lambda row: (
            abs(row["actual"])
            if row["activate_97"]
            else row["error_baseline"]
        ),
        axis=1,
    )

    columns = [
        "date",
        "actual",
        "predicted",
        "saturday_zero_rate",
        "activate_95",
        "activate_97",
        "activate_98",
        "error_baseline",
        "error_hybrid_95",
        "error_hybrid_97",
    ]

    result = df[columns].sort_values("date")

    result.to_csv(OUTPUT, index=False)

    print("\nSATURDAY WINDOW ANALYSIS")
    print(result.to_string(index=False))

    print("\nACTIVATION SUMMARY")
    print("95%:", result["activate_95"].sum())
    print("97%:", result["activate_97"].sum())
    print("98%:", result["activate_98"].sum())

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
