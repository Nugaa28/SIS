
from pathlib import Path

import pandas as pd


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "processed_transactions_v3.csv"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "daily_product_sales.csv"
)

PRODUCT_CATEGORIES = [
    "regular_product",
    "special_product",
]

EXPECTED_TOTALS = {
    "gross_product_revenue": 9_838_747.954,
    "product_return_value": 0.0,
    "product_cancellation_value": 247_831.810,
    "net_product_revenue": 9_590_916.144,
}


# =====================================================
# 2. LOAD DATA
# =====================================================

print("[1] LOADING TRANSACTIONS")

data = pd.read_csv(INPUT_PATH)

data["InvoiceDate"] = pd.to_datetime(
    data["InvoiceDate"],
    errors="coerce"
)

data = data.dropna(subset=["InvoiceDate"]).copy()

print(f"Valid transaction rows: {len(data):,}")


# =====================================================
# 3. DEFINE COMPLETE CALENDAR
# =====================================================

start_date = data["InvoiceDate"].min().normalize()
end_date = data["InvoiceDate"].max().normalize()

full_dates = pd.date_range(
    start=start_date,
    end=end_date,
    freq="D"
)

print(f"Start date: {start_date.date()}")
print(f"End date: {end_date.date()}")
print(f"Calendar days: {len(full_dates)}")


# =====================================================
# 4. FILTER PRODUCT TRANSACTIONS
# =====================================================

print("\n[2] FILTERING PRODUCT CATEGORIES")

product_data = data[
    data["business_category"].isin(PRODUCT_CATEGORIES)
].copy()

product_data["date"] = (
    product_data["InvoiceDate"].dt.normalize()
)

print(f"Product rows: {len(product_data):,}")

print("\nCategory distribution:")
print(
    product_data["business_category"]
    .value_counts()
    .to_string()
)


# =====================================================
# 5. PREPARE SALES INVOICE COUNTER
# =====================================================

product_data["sale_invoice"] = (
    product_data["InvoiceNo"]
    .where(product_data["is_sale"])
)


# =====================================================
# 6. DAILY AGGREGATION
# =====================================================

print("\n[3] AGGREGATING DAILY PRODUCT METRICS")

daily = product_data.groupby("date").agg(
    gross_product_revenue=(
        "gross_revenue", "sum"
    ),

    product_return_value=(
        "return_value", "sum"
    ),

    product_cancellation_value=(
        "cancellation_value", "sum"
    ),

    net_product_revenue=(
        "net_revenue", "sum"
    ),

    gross_product_quantity=(
        "gross_quantity", "sum"
    ),

    product_sales_line_count=(
        "is_sale", "sum"
    ),

    product_cancellation_line_count=(
        "is_cancellation_effective", "sum"
    ),

    product_transaction_count=(
        "sale_invoice", "nunique"
    ),
)


# =====================================================
# 7. COMPLETE DAILY CALENDAR
# =====================================================

daily = daily.reindex(full_dates)

daily.index.name = "date"

daily = daily.fillna(0)

count_columns = [
    "gross_product_quantity",
    "product_sales_line_count",
    "product_cancellation_line_count",
    "product_transaction_count",
]

daily[count_columns] = daily[count_columns].astype(int)


# =====================================================
# 8. FINANCIAL RECONCILIATION
# =====================================================

print("\n[4] FINANCIAL RECONCILIATION")

for column, expected in EXPECTED_TOTALS.items():

    actual = daily[column].sum()

    difference = actual - expected

    print(
        f"{column}: {actual:,.3f} "
        f"| Difference: {difference:.6f}"
    )

    if abs(difference) > 0.001:
        raise ValueError(
            f"Reconciliation failed for {column}"
        )

print("\nAll financial totals reconciled.")


# =====================================================
# 9. SAVE DATASET
# =====================================================

daily = daily.reset_index()

daily.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n[5] DATASET SAVED")
print(OUTPUT_PATH)

print("\nFinal shape:", daily.shape)

print("\nPreview:")
print(daily.head().to_string(index=False))

print("\nZero revenue days:",
      (daily["net_product_revenue"] == 0).sum())

print("\nDONE.")
