
from pathlib import Path

import pandas as pd
from statsmodels.tsa.stattools import adfuller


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

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "ai_ml"
    / "forecasting"
    / "diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "net_product_revenue"
TEST_SIZE = 0.20
SEASONAL_PERIOD = 7
SIGNIFICANCE_LEVEL = 0.05


# =====================================================
# 2. LOAD DATA AND TRAINING SPLIT
# =====================================================

print("[1] LOADING DATA")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

if df[TARGET].isna().any():
    raise ValueError("Missing target values detected.")

if (df[TARGET] < 0).any():
    raise ValueError("Negative target values detected.")

# Verify daily frequency
expected_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D"
)

actual_dates = pd.DatetimeIndex(df["date"])

if not actual_dates.equals(expected_dates):
    raise ValueError("Missing or irregular dates detected.")

split_index = int(len(df) * (1 - TEST_SIZE))

train = df.iloc[:split_index].copy()

y_train = (
    train
    .set_index("date")[TARGET]
    .astype(float)
)

print("Total observations:", len(df))
print("Training observations:", len(y_train))

print(
    "Training period:",
    y_train.index.min(),
    "to",
    y_train.index.max()
)


# =====================================================
# 3. GENERATE DIFFERENCED SERIES
# =====================================================

print("\n[2] GENERATING DIFFERENCED SERIES")

series = {
    "original": y_train,

    "first_difference": (
        y_train.diff().dropna()
    ),

    "seasonal_difference": (
        y_train.diff(SEASONAL_PERIOD).dropna()
    ),

    "combined_difference": (
        y_train
        .diff()
        .diff(SEASONAL_PERIOD)
        .dropna()
    ),
}

for name, values in series.items():
    print(f"{name}: {len(values)} observations")


# =====================================================
# 4. ADF TEST
# =====================================================

print("\n[3] RUNNING ADF TESTS")


def run_adf(name, values):

    values = values.dropna().astype(float)

    if len(values) < 30:
        raise ValueError(
            f"Insufficient observations for ADF test: {name}"
        )

    if values.nunique() <= 1:
        raise ValueError(
            f"Series has no variation: {name}"
        )

    result = adfuller(
        values,
        autolag="AIC",
        result_object=True
    )

    p_value = result.pvalue

    conclusion = (
        "stationary"
        if p_value < SIGNIFICANCE_LEVEL
        else "non_stationary"
    )

    return {
        "series": name,
        "observations": len(values),
        "ADF_statistic": result.statistic,
        "p_value": p_value,

        # statsmodels 0.15.0
        "used_lag": result.lags,

        "critical_value_1%": result.critical_values["1%"],
        "critical_value_5%": result.critical_values["5%"],
        "critical_value_10%": result.critical_values["10%"],

        "conclusion": conclusion,
    }


results = []

for name, values in series.items():

    result = run_adf(name, values)

    results.append(result)

    print(f"\n{name.upper()}")

    print("Observations:", result["observations"])
    print("ADF Statistic:", round(result["ADF_statistic"], 4))
    print("p-value:", round(result["p_value"], 6))
    print("Used lag:", result["used_lag"])
    print("Conclusion:", result["conclusion"])


# =====================================================
# 5. SAVE RESULTS
# =====================================================

print("\n[4] SAVING RESULTS")

results_df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "differencing_analysis.csv"

results_df.to_csv(
    output_path,
    index=False
)

print("Saved:", output_path)


# =====================================================
# 6. DISPLAY SUMMARY
# =====================================================

print("\n[5] DIFFERENCING COMPARISON")

summary_columns = [
    "series",
    "observations",
    "ADF_statistic",
    "p_value",
    "used_lag",
    "conclusion",
]

print(
    results_df[summary_columns]
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 7. INTERPRETATION
# =====================================================

print("\n[6] INTERPRETATION")

stationary_series = results_df.loc[
    results_df["conclusion"] == "stationary",
    "series"
].tolist()

if stationary_series:

    print(
        "Stationary transformations:",
        ", ".join(stationary_series)
    )

else:

    print(
        "No tested transformation achieved stationarity "
        "at the selected significance level."
    )

print("\nDONE.")
