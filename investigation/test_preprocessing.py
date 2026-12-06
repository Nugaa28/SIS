
from src.data_loader import load_dataset

from src.preprocessing import (
    run_preprocessing,
    classify_stockcode_patterns,
    inspect_unknown_stockcodes
)


# =====================================================
# LOAD DATASET
# =====================================================

df = load_dataset(
    "data/raw/online_retail_II.xlsx"
)


# =====================================================
# RUN PREPROCESSING
# =====================================================

result = run_preprocessing(df)

processed = result["processed_data"]
diagnostics = result["diagnostics"]
daily = result["daily_data"]


# =====================================================
# STOCKCODE CLASSIFICATION
# =====================================================

processed = classify_stockcode_patterns(
    processed
)

unknown_summary = inspect_unknown_stockcodes(
    processed
)


# =====================================================
# VALIDATION
# =====================================================

print("\n========== PIPELINE VALIDATION ==========")

# Original row count must be preserved
assert len(processed) == len(df)

# Revenue reconciliation
expected_net = (
    processed["gross_revenue"].sum()
    - processed["return_value"].sum()
    - processed["cancellation_value"].sum()
)

actual_net = processed["net_revenue"].sum()

assert abs(expected_net - actual_net) < 0.01

# No infinite revenue values
assert processed["net_revenue"].map(
    lambda x: abs(x) != float("inf")
).all()

# Daily aggregation reconciliation
valid_dates = processed["InvoiceDate"].notna()

assert abs(
    daily["net_revenue"].sum()
    - processed.loc[valid_dates, "net_revenue"].sum()
) < 0.01

print("Row preservation       : PASSED")
print("Revenue reconciliation : PASSED")
print("Infinite value check   : PASSED")
print("Daily aggregation      : PASSED")

print("\nPreprocessing pipeline completed.")
