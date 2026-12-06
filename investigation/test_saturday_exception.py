
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "daily_product_sales.csv"

TARGET = "net_product_revenue"
TEST_DATE = pd.Timestamp("2009-12-05")

MIN_TRAIN_SIZE = 14
SEASONAL_PERIOD = 7


def main():
    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])
    df[TARGET] = pd.to_numeric(df[TARGET])

    df = df.sort_values("date").set_index("date")

    series = df[TARGET].asfreq("D")

    train = series.loc[series.index < TEST_DATE]
    actual = series.loc[TEST_DATE]

    print("\n[1] EXCEPTION DATE")
    print("Date:", TEST_DATE.date())
    print("Actual:", actual)

    if len(train) < MIN_TRAIN_SIZE:
        raise ValueError("Insufficient training observations.")

    print("\n[2] TRAINING DATA")
    print("Training observations:", len(train))
    print("Training range:", train.index.min(), "to", train.index.max())

    saturday_train = train[train.index.day_of_week == 5]

    zero_rate = (saturday_train == 0).mean()

    print("\n[3] SATURDAY ZERO RATE")
    print("Saturday observations:", len(saturday_train))
    print("Zero-sales Saturdays:", (saturday_train == 0).sum())
    print("Zero-sales rate:", round(zero_rate * 100, 2), "%")

    print("\n[4] THRESHOLD DECISIONS")

    for threshold in [0.95, 0.97, 0.98]:
        activated = zero_rate >= threshold

        print(
            f"Threshold {threshold:.0%}: "
            f"{'ACTIVATED' if activated else 'NOT ACTIVATED'}"
        )

    print("\n[5] SEASONAL NAIVE BASELINE")

    baseline = train.iloc[-SEASONAL_PERIOD]

    print("Baseline prediction:", baseline)
    print("Actual:", actual)
    print("Baseline absolute error:", abs(actual - baseline))


if __name__ == "__main__":
    main()
