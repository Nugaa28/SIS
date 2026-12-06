
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose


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

FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "net_product_revenue"
SEASONAL_PERIOD = 7
MAX_LAGS = 35


# =====================================================
# 2. LOAD DATA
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

y = df.set_index("date")[TARGET].astype(float)

print("Observations:", len(y))
print("Date range:", y.index.min(), "to", y.index.max())
print("Target:", TARGET)


# =====================================================
# 3. ADF STATIONARITY TEST
# =====================================================

print("\n[2] ADF STATIONARITY TEST")

adf_result = adfuller(y, autolag="AIC")

adf_statistic = adf_result[0]
p_value = adf_result[1]
used_lag = adf_result[2]
observations = adf_result[3]
critical_values = adf_result[4]

is_stationary = p_value < 0.05

print("ADF Statistic:", round(adf_statistic, 4))
print("p-value:", round(p_value, 6))
print("Used lag:", used_lag)
print("Observations:", observations)

for key, value in critical_values.items():
    print(f"Critical Value {key}: {value:.4f}")

print(
    "Conclusion:",
    "Stationary" if is_stationary else "Non-stationary"
)

adf_df = pd.DataFrame([{
    "ADF Statistic": adf_statistic,
    "p_value": p_value,
    "used_lag": used_lag,
    "observations": observations,
    "critical_value_1%": critical_values["1%"],
    "critical_value_5%": critical_values["5%"],
    "critical_value_10%": critical_values["10%"],
    "conclusion": (
        "stationary" if is_stationary else "non_stationary"
    )
}])

adf_df.to_csv(
    OUTPUT_DIR / "stationarity_test.csv",
    index=False
)


# =====================================================
# 4. ACF AND PACF
# =====================================================

print("\n[3] AUTOCORRELATION ANALYSIS")

acf_values = acf(
    y,
    nlags=MAX_LAGS,
    fft=True
)

pacf_values = pacf(
    y,
    nlags=MAX_LAGS,
    method="ywm"
)

acf_df = pd.DataFrame({
    "lag": range(len(acf_values)),
    "acf": acf_values,
    "pacf": pacf_values
})

acf_df.to_csv(
    OUTPUT_DIR / "autocorrelation.csv",
    index=False
)

print(acf_df.head(15).round(4).to_string(index=False))


# =====================================================
# 5. SEASONAL DECOMPOSITION
# =====================================================

print("\n[4] SEASONAL DECOMPOSITION")

decomposition = seasonal_decompose(
    y,
    model="additive",
    period=SEASONAL_PERIOD,
    extrapolate_trend="freq"
)

decomposition_df = pd.DataFrame({
    "date": y.index,
    "observed": y.values,
    "trend": decomposition.trend.values,
    "seasonal": decomposition.seasonal.values,
    "residual": decomposition.resid.values
})

decomposition_df.to_csv(
    OUTPUT_DIR / "decomposition.csv",
    index=False
)

print("Decomposition completed.")
print("Seasonal period:", SEASONAL_PERIOD)


# =====================================================
# 6. VISUALIZATION: TIME SERIES
# =====================================================

print("\n[5] GENERATING FIGURES")

plt.figure(figsize=(14, 5))

plt.plot(y.index, y.values)

plt.title("Daily Net Product Revenue")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "daily_revenue.png",
    dpi=150
)

plt.close()


# =====================================================
# 7. VISUALIZATION: ACF AND PACF
# =====================================================

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

axes[0].stem(
    range(len(acf_values)),
    acf_values
)

axes[0].set_title("Autocorrelation Function (ACF)")
axes[0].set_xlabel("Lag")
axes[0].set_ylabel("ACF")
axes[0].grid(alpha=0.3)

axes[1].stem(
    range(len(pacf_values)),
    pacf_values
)

axes[1].set_title("Partial Autocorrelation Function (PACF)")
axes[1].set_xlabel("Lag")
axes[1].set_ylabel("PACF")
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "acf_pacf.png",
    dpi=150
)

plt.close()


# =====================================================
# 8. VISUALIZATION: DECOMPOSITION
# =====================================================

fig, axes = plt.subplots(
    4,
    1,
    figsize=(14, 11),
    sharex=True
)

components = [
    (y.values, "Observed"),
    (decomposition.trend.values, "Trend"),
    (decomposition.seasonal.values, "Seasonal"),
    (decomposition.resid.values, "Residual")
]

for ax, (values, title) in zip(axes, components):

    ax.plot(y.index, values)

    ax.set_title(title)
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "seasonal_decomposition.png",
    dpi=150
)

plt.close()


# =====================================================
# 9. SUMMARY
# =====================================================

print("\n[6] SUMMARY")

print("Stationarity:", adf_df.iloc[0]["conclusion"])

print(
    "ADF p-value:",
    round(p_value, 6)
)

print(
    "Lag 7 ACF:",
    round(acf_values[7], 4)
)

print(
    "Lag 7 PACF:",
    round(pacf_values[7], 4)
)

print("\nOUTPUT FILES")

print("Stationarity:", OUTPUT_DIR / "stationarity_test.csv")
print("Autocorrelation:", OUTPUT_DIR / "autocorrelation.csv")
print("Decomposition:", OUTPUT_DIR / "decomposition.csv")

print("Figures:", FIGURE_DIR)

print("\nDONE.")
