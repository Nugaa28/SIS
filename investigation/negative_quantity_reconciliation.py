
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_dataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/online_retail_II.xlsx"

OUTPUT_DIR = Path("reports/investigation")

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "UnitPrice",
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def validate_columns(df):
    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )


def safe_numeric(series):
    """
    Convert values to numeric.
    Invalid and non-finite values become NaN.
    """
    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    values = values.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return values


# ============================================================
# 3. RECONCILIATION
# ============================================================

def run_reconciliation(df):

    validate_columns(df)

    data = df.copy()

    # Normalize fields used in the audit.
    data["InvoiceNo"] = (
        data["InvoiceNo"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    data["Quantity"] = safe_numeric(
        data["Quantity"]
    )

    data["UnitPrice"] = safe_numeric(
        data["UnitPrice"]
    )

    # --------------------------------------------------------
    # Identify negative quantity records
    # --------------------------------------------------------

    valid_quantity = data["Quantity"].notna()

    negative_quantity = (
        valid_quantity
        & (data["Quantity"] < 0)
    )

    negative = data.loc[
        negative_quantity
    ].copy()

    # --------------------------------------------------------
    # Identify cancellation prefix
    # --------------------------------------------------------

    negative["is_cancellation_prefix"] = (
        negative["InvoiceNo"]
        .str.upper()
        .str.startswith("C", na=False)
    )

    # --------------------------------------------------------
    # Split into mutually exclusive categories
    # --------------------------------------------------------

    cancellation = (
        negative["is_cancellation_prefix"]
    )

    non_cancellation = ~cancellation

    negative_price = (
        non_cancellation
        & (negative["UnitPrice"] < 0)
    )

    zero_price = (
        non_cancellation
        & (negative["UnitPrice"] == 0)
    )

    positive_price = (
        non_cancellation
        & (negative["UnitPrice"] > 0)
    )

    missing_price = (
        non_cancellation
        & negative["UnitPrice"].isna()
    )

    conditions = [
        cancellation,
        negative_price,
        zero_price,
        positive_price,
        missing_price,
    ]

    categories = [
        "cancellation_negative_quantity",
        "non_cancellation_negative_price",
        "non_cancellation_zero_price",
        "non_cancellation_positive_price",
        "non_cancellation_missing_price",
    ]

    negative["audit_category"] = np.select(
        conditions,
        categories,
        default="unclassified"
    )

    # --------------------------------------------------------
    # Reconciliation summary
    # --------------------------------------------------------

    category_order = categories + ["unclassified"]

    reconciliation = (
        negative["audit_category"]
        .value_counts()
        .reindex(category_order, fill_value=0)
        .rename_axis("audit_category")
        .reset_index(name="rows")
    )

    reconciliation["percentage"] = (
        reconciliation["rows"]
        / max(len(negative), 1)
        * 100
    )

    total_negative = len(negative)
    classified_total = int(
        reconciliation["rows"].sum()
    )

    reconciliation.loc[len(reconciliation)] = [
        "TOTAL_NEGATIVE_QUANTITY",
        total_negative,
        100.0 if total_negative else 0.0,
    ]

    # --------------------------------------------------------
    # Validate reconciliation
    # --------------------------------------------------------

    assert classified_total == total_negative, (
        "Reconciliation failed: category totals "
        "do not match negative quantity rows."
    )

    assert (
        negative["audit_category"] != "unclassified"
    ).all(), (
        "Some negative quantity rows remain unclassified."
    )

    # --------------------------------------------------------
    # Add financial diagnostic column
    # --------------------------------------------------------

    negative["line_value_diagnostic"] = (
        negative["Quantity"]
        * negative["UnitPrice"]
    )

    # This is a diagnostic value only.
    # It does not confirm revenue eligibility.

    # --------------------------------------------------------
    # Description summary
    # --------------------------------------------------------

    negative["description_audit"] = (
        negative["Description"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("[MISSING DESCRIPTION]")
    )

    description_summary = (
        negative.groupby(
            ["description_audit", "audit_category"],
            dropna=False
        )
        .agg(
            rows=("Quantity", "size"),
            total_quantity=("Quantity", "sum"),
            average_unit_price=("UnitPrice", "mean"),
            total_line_value=(
                "line_value_diagnostic",
                "sum"
            ),
        )
        .reset_index()
        .sort_values(
            ["rows", "description_audit"],
            ascending=[False, True]
        )
    )

    # --------------------------------------------------------
    # StockCode summary
    # --------------------------------------------------------

    negative["stockcode_audit"] = (
        negative["StockCode"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("[MISSING STOCKCODE]")
    )

    stockcode_summary = (
        negative.groupby(
            ["stockcode_audit", "audit_category"],
            dropna=False
        )
        .agg(
            rows=("Quantity", "size"),
            total_quantity=("Quantity", "sum"),
            average_unit_price=("UnitPrice", "mean"),
            total_line_value=(
                "line_value_diagnostic",
                "sum"
            ),
        )
        .reset_index()
        .sort_values(
            ["rows", "stockcode_audit"],
            ascending=[False, True]
        )
    )

    # --------------------------------------------------------
    # Data quality diagnostics
    # --------------------------------------------------------

    invalid_quantity_rows = int(
        data["Quantity"].isna().sum()
    )

    missing_invoice_rows = int(
        negative["InvoiceNo"].isna().sum()
    )

    missing_description_rows = int(
        negative["Description"].isna().sum()
    )

    # --------------------------------------------------------
    # Save audit outputs
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reconciliation.to_csv(
        OUTPUT_DIR / "negative_quantity_reconciliation.csv",
        index=False
    )

    description_summary.to_csv(
        OUTPUT_DIR / "negative_quantity_by_description.csv",
        index=False
    )

    stockcode_summary.to_csv(
        OUTPUT_DIR / "negative_quantity_by_stockcode.csv",
        index=False
    )

    negative.to_csv(
        OUTPUT_DIR / "negative_quantity_detail.csv",
        index=False
    )

    # --------------------------------------------------------
    # Terminal report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("       SIS NEGATIVE QUANTITY RECONCILIATION")
    print("=" * 65)

    print("\n[1] DATASET SUMMARY")

    print(f"Total dataset rows       : {len(data):,}")
    print(f"Negative quantity rows   : {total_negative:,}")
    print(f"Invalid quantity rows    : {invalid_quantity_rows:,}")

    print("\n[2] MUTUALLY EXCLUSIVE RECONCILIATION")

    print(
        reconciliation.to_string(
            index=False,
            formatters={
                "percentage": lambda x: f"{x:.2f}%"
            }
        )
    )

    print("\n[3] DESCRIPTION SUMMARY (TOP 20)")

    print(
        description_summary.head(20).to_string(
            index=False
        )
    )

    print("\n[4] STOCKCODE SUMMARY (TOP 20)")

    print(
        stockcode_summary.head(20).to_string(
            index=False
        )
    )

    print("\n[5] DATA QUALITY")

    print(
        f"Missing InvoiceNo       : {missing_invoice_rows:,}"
    )

    print(
        f"Missing Description     : {missing_description_rows:,}"
    )

    print(
        f"Missing UnitPrice       : "
        f"{negative['UnitPrice'].isna().sum():,}"
    )

    print("\n[6] RECONCILIATION VALIDATION")

    print(
        f"Negative quantity rows  : {total_negative:,}"
    )

    print(
        f"Classified rows         : {classified_total:,}"
    )

    print(
        f"Difference              : "
        f"{total_negative - classified_total:,}"
    )

    print(
        "Status                  : "
        "PASS" if classified_total == total_negative
        else "FAILED"
    )

    print("\n[7] OUTPUT FILES")

    print(OUTPUT_DIR / "negative_quantity_reconciliation.csv")
    print(OUTPUT_DIR / "negative_quantity_by_description.csv")
    print(OUTPUT_DIR / "negative_quantity_by_stockcode.csv")
    print(OUTPUT_DIR / "negative_quantity_detail.csv")

    print("\n" + "=" * 65)

    return negative, reconciliation


# ============================================================
# 4. MAIN
# ============================================================

def main():

    print("\nLoading SIS dataset...")

    df = load_dataset(DATA_PATH)

    print("\nRunning negative quantity reconciliation...")

    run_reconciliation(df)


if __name__ == "__main__":
    main()
