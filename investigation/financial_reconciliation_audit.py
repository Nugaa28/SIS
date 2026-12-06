"""
SIS - Financial Reconciliation Audit V3

Purpose
-------
1. Product Revenue is the primary business-performance metric.
2. Transaction Revenue is the reconciliation metric covering product and
   non-product activity, cancellations, returns, and price adjustments.

This audit does NOT delete or modify source rows.
It creates row-level financial classifications and independent aggregates.

Run from the project root:
    python -m investigation.financial_reconciliation_audit
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_dataset
from src.preprocessing import (
    preprocess_retail,
    classify_stockcode_patterns,
)
from src.business_classification import classify_business_categories


DATASET_PATH = "data/raw/online_retail_II.xlsx"
OUTPUT_DIR = Path("reports/financial_reconciliation_v3")

PRODUCT_CATEGORIES = {"regular_product", "special_product"}
TOLERANCE = 0.01


def money(value):
    """Format a numeric value for readable audit output."""
    return f"{float(value):,.2f}"


def require_columns(data, columns):
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns for V3 audit: {missing}")


def prepare_audit_data(raw_df):
    """
    Apply the project's existing classification functions, then construct
    independent financial masks from the row-level source fields.
    """
    data = preprocess_retail(raw_df.copy())
    data = classify_stockcode_patterns(data)
    data = classify_business_categories(data)

    require_columns(
        data,
        [
            "InvoiceNo",
            "Quantity",
            "UnitPrice",
            "_sis_revenue",
            "is_cancellation",
            "business_category",
        ],
    )

    # Preserve a stable pointer to the original row position.
    data = data.copy()
    data.insert(0, "source_row_id", np.arange(len(data), dtype="int64"))

    quantity = pd.to_numeric(data["Quantity"], errors="coerce")
    unit_price = pd.to_numeric(data["UnitPrice"], errors="coerce")
    line_value = quantity * unit_price

    valid_numeric = (
        quantity.notna()
        & unit_price.notna()
        & np.isfinite(quantity)
        & np.isfinite(unit_price)
        & np.isfinite(line_value)
    )

    # Prefix-based identity is retained separately from financial treatment.
    # Negative-quantity C-prefixed rows are effective cancellations.
    # Positive-quantity C-prefixed exceptions are isolated: they are neither
    # ordinary gross sales nor cancellation deductions in this audit.
    cancellation = (
        data["is_cancellation"].fillna(False).astype(bool)
    )

    positive_quantity = quantity > 0
    negative_quantity = quantity < 0
    effective_cancellation = cancellation & negative_quantity

    product = data["business_category"].isin(PRODUCT_CATEGORIES)

    positive_price = unit_price > 0
    negative_price = unit_price < 0

    # Product and non-product categories are mutually exclusive here.
    # Missing/unrecognized business categories are treated as non-product
    # for reconciliation, but remain visible in the category report.
    data["audit_valid_numeric"] = valid_numeric
    data["audit_is_product"] = product
    data["audit_is_cancellation"] = cancellation
    data["audit_cancellation_exception_positive_quantity"] = (
        cancellation & positive_quantity
    )

    # Positive sales: positive quantity and positive unit price.
    data["audit_gross_product"] = (
        valid_numeric & product & positive_quantity & positive_price
        & ~cancellation
    )
    data["audit_gross_non_product"] = (
        valid_numeric & ~product & positive_quantity & positive_price
        & ~cancellation
    )
    data["audit_gross_transaction"] = (
        data["audit_gross_product"] | data["audit_gross_non_product"]
    )

    # Returns: negative quantity with positive unit price, excluding
    # cancellation invoices. These remain "return candidates", not
    # confirmed customer returns.
    data["audit_return_product"] = (
        valid_numeric & product & negative_quantity & positive_price
        & ~cancellation
    )
    data["audit_return_non_product"] = (
        valid_numeric & ~product & negative_quantity & positive_price
        & ~cancellation
    )
    data["audit_return_transaction"] = (
        data["audit_return_product"] | data["audit_return_non_product"]
    )

    # Effective cancellations are negative-quantity rows on C-prefixed
    # invoices. Positive-quantity prefix exceptions are not cancellation
    # deductions and remain eligible for ordinary transaction treatment.
    data["audit_cancellation_product"] = (
        valid_numeric & product & effective_cancellation
    )
    data["audit_cancellation_non_product"] = (
        valid_numeric & ~product & effective_cancellation
    )
    data["audit_cancellation_transaction"] = (
        data["audit_cancellation_product"]
        | data["audit_cancellation_non_product"]
    )

    # Negative UnitPrice records are isolated as price adjustments/review
    # items. They are not treated as ordinary product sales or returns.
    data["audit_negative_price_adjustment"] = (
        valid_numeric & negative_price & ~effective_cancellation
    )
    data["audit_bad_debt_adjustment"] = (
        data["audit_negative_price_adjustment"]
        & data.get(
            "Description",
            pd.Series("", index=data.index),
        )
        .astype("string")
        .str.strip()
        .str.casefold()
        .eq("adjust bad debt")
    )
    data["audit_other_negative_price"] = (
        data["audit_negative_price_adjustment"]
        & ~data["audit_bad_debt_adjustment"]
    )

    # Invalid numeric rows are not included in financial totals.
    data["audit_invalid_numeric"] = ~valid_numeric

    # Row-level signed values for each financial component.
    data["audit_gross_product_value"] = np.where(
        data["audit_gross_product"], line_value, 0.0
    )
    data["audit_gross_non_product_value"] = np.where(
        data["audit_gross_non_product"], line_value, 0.0
    )
    data["audit_return_product_value"] = np.where(
        data["audit_return_product"], line_value.abs(), 0.0
    )
    data["audit_return_non_product_value"] = np.where(
        data["audit_return_non_product"], line_value.abs(), 0.0
    )
    data["audit_cancellation_product_value"] = np.where(
        data["audit_cancellation_product"], line_value.abs(), 0.0
    )
    data["audit_cancellation_non_product_value"] = np.where(
        data["audit_cancellation_non_product"], line_value.abs(), 0.0
    )
    data["audit_negative_price_adjustment_signed"] = np.where(
        data["audit_negative_price_adjustment"], line_value, 0.0
    )
    data["audit_bad_debt_adjustment_signed"] = np.where(
        data["audit_bad_debt_adjustment"], line_value, 0.0
    )
    data["audit_other_negative_price_signed"] = np.where(
        data["audit_other_negative_price"], line_value, 0.0
    )

    # Cancellation invoices are represented as negative values regardless
    # of the sign stored in the source line value.
    data["audit_cancellation_signed"] = np.where(
        data["audit_cancellation_transaction"],
        -line_value.abs(),
        0.0,
    )

    # Independent transaction-net basis: signed value of valid rows,
    # excluding positive-quantity C-prefix exceptions and normalizing
    # effective cancellation rows to negative values.
    data["audit_transaction_signed_value"] = np.where(
        valid_numeric & ~data["audit_cancellation_exception_positive_quantity"],
        line_value,
        0.0,
    )
    data.loc[
        data["audit_cancellation_transaction"],
        "audit_transaction_signed_value",
    ] = -line_value.loc[
        data["audit_cancellation_transaction"]
    ].abs()

    # Product net excludes non-product lines and negative-price adjustments.
    # Product sales, return candidates, and cancellations are kept distinct.
    data["audit_product_net_contribution"] = (
        data["audit_gross_product_value"]
        - data["audit_return_product_value"]
        - data["audit_cancellation_product_value"]
    )

    # Transaction operational net mirrors ordinary sales/return/cancellation
    # treatment, before negative-price adjustments.
    data["audit_transaction_operational_net"] = (
        data["audit_gross_transaction"].astype(float) * line_value
        - data["audit_return_transaction"].astype(float) * line_value.abs()
        - data["audit_cancellation_transaction"].astype(float) * line_value.abs()
    )

    return data


def build_reconciliation(data, raw_row_count):
    """Build summary metrics, category bridge, and validation checks."""
    total_rows = len(data)

    product_gross = data["audit_gross_product_value"].sum()
    product_returns = data["audit_return_product_value"].sum()
    product_cancellations = data["audit_cancellation_product_value"].sum()
    product_net = data["audit_product_net_contribution"].sum()

    non_product_gross = data["audit_gross_non_product_value"].sum()
    non_product_returns = data["audit_return_non_product_value"].sum()
    non_product_cancellations = data[
        "audit_cancellation_non_product_value"
    ].sum()

    transaction_gross = product_gross + non_product_gross
    transaction_returns = product_returns + non_product_returns
    transaction_cancellations = (
        product_cancellations + non_product_cancellations
    )

    bad_debt_signed = data["audit_bad_debt_adjustment_signed"].sum()
    other_negative_price_signed = data[
        "audit_other_negative_price_signed"
    ].sum()
    negative_price_adjustment_signed = (
        bad_debt_signed + other_negative_price_signed
    )

    transaction_operational_net = (
        transaction_gross - transaction_returns - transaction_cancellations
    )
    transaction_net_including_adjustments = (
        transaction_operational_net + negative_price_adjustment_signed
    )

    # Independently calculated signed transaction total from row-level data.
    transaction_net_direct = data["audit_transaction_signed_value"].sum()

    # Product category reconciliation.
    category = (
        data.groupby("business_category", dropna=False)
        .agg(
            row_count=("source_row_id", "size"),
            gross_product_value=("audit_gross_product_value", "sum"),
            return_candidate_value=("audit_return_product_value", "sum"),
            cancellation_value=("audit_cancellation_product_value", "sum"),
            product_net_contribution=("audit_product_net_contribution", "sum"),
        )
        .sort_values("gross_product_value", ascending=False)
    )

    # Existing preprocessing net revenue is a comparator, not the V3
    # source of truth. It excludes negative UnitPrice rows by design.
    preprocessing_net = (
        data["net_revenue"].sum()
        if "net_revenue" in data.columns
        else np.nan
    )

    checks = [
        (
            "Row preservation",
            total_rows == raw_row_count,
            f"raw={raw_row_count:,}; analyzed={total_rows:,}",
        ),
        (
            "Product revenue bridge",
            abs(
                product_net
                - (product_gross - product_returns - product_cancellations)
            ) < TOLERANCE,
            "product net = product gross - returns - cancellations",
        ),
        (
            "Transaction revenue bridge",
            abs(
                transaction_net_including_adjustments
                - transaction_net_direct
            ) < TOLERANCE,
            "transaction net bridge compared with direct signed row total",
        ),
        (
            "Category row-count reconciliation",
            int(category["row_count"].sum()) == total_rows,
            f"category rows={int(category['row_count'].sum()):,}; total={total_rows:,}",
        ),
    ]

    if pd.notna(preprocessing_net):
        checks.append(
            (
                "Preprocessing net comparator",
                abs(preprocessing_net - transaction_operational_net) < TOLERANCE,
                (
                    f"preprocessing={preprocessing_net:,.2f}; "
                    f"V3 operational={transaction_operational_net:,.2f}"
                ),
            )
        )

    summary = pd.DataFrame(
        [
            ("Product gross revenue", product_gross),
            ("Product return candidate value", product_returns),
            ("Product cancellation value", product_cancellations),
            ("Net product revenue", product_net),
            ("Non-product gross transaction value", non_product_gross),
            ("Non-product return candidate value", non_product_returns),
            ("Non-product cancellation value", non_product_cancellations),
            ("Total transaction gross value", transaction_gross),
            ("Total transaction return candidate value", transaction_returns),
            ("Total transaction cancellation value", transaction_cancellations),
            ("Bad debt adjustment (signed)", bad_debt_signed),
            ("Other negative-price adjustment (signed)", other_negative_price_signed),
            ("Transaction operational net", transaction_operational_net),
            ("Transaction net including negative-price adjustments", transaction_net_including_adjustments),
            ("Transaction net direct row-level total", transaction_net_direct),
            ("Preprocessing net revenue comparator", preprocessing_net),
            ("Invalid numeric rows", int(data["audit_invalid_numeric"].sum())),
            ("Negative-price adjustment rows", int(data["audit_negative_price_adjustment"].sum())),
            ("Bad debt adjustment rows", int(data["audit_bad_debt_adjustment"].sum())),
            ("Other negative-price rows", int(data["audit_other_negative_price"].sum())),
            ("Missing invoice rows", int(data["InvoiceNo"].isna().sum())),
            ("Unclassified business category rows", int(data["business_category"].isna().sum())),
            ("Total rows", total_rows),
        ],
        columns=["metric", "value"],
    )

    return summary, category, checks


def main():
    print("\nLoading source dataset...")
    raw_df = load_dataset(DATASET_PATH)
    original_rows = len(raw_df)

    print("\nApplying existing preprocessing and business classification...")
    data = prepare_audit_data(raw_df)

    print("\nBuilding independent V3 reconciliation...")
    summary, category, checks = build_reconciliation(data, original_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "financial_reconciliation_summary.csv", index=False)
    category.to_csv(OUTPUT_DIR / "financial_reconciliation_by_business_category.csv")
    data.to_csv(OUTPUT_DIR / "financial_reconciliation_row_audit.csv", index=False)

    print("\n" + "=" * 76)
    print("                 SIS FINANCIAL RECONCILIATION AUDIT V3")
    print("=" * 76)

    print("\n[1] PRIMARY METRIC: PRODUCT REVENUE")
    for _, row in summary.iloc[0:4].iterrows():
        print(f"{row['metric']:<52}: {float(row['value']):>18,.2f}")

    print("\n[2] RECONCILIATION METRIC: TRANSACTION REVENUE")
    for _, row in summary.iloc[4:16].iterrows():
        value = row["value"]
        if pd.isna(value):
            rendered = "N/A"
        elif isinstance(value, (int, np.integer)):
            rendered = f"{int(value):,}"
        else:
            rendered = f"{float(value):,.2f}"
        print(f"{row['metric']:<52}: {rendered:>18}")

    print("\n[3] DATA QUALITY COUNTS")
    for _, row in summary.iloc[16:].iterrows():
        print(f"{row['metric']:<52}: {int(row['value']):>18,}")

    print("\n[4] BUSINESS CATEGORY RECONCILIATION")
    print(category.to_string())

    print("\n[5] VALIDATION CHECKS")
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")

    failed = [name for name, passed, _ in checks if not passed]
    print("\n[6] AUDIT RESULT")
    if failed:
        print("REVIEW REQUIRED. One or more reconciliation checks failed:")
        for name in failed:
            print(f"- {name}")
    else:
        print("STRUCTURAL RECONCILIATION CHECKS PASSED.")
        print("Business classification and adjustment semantics still require audit approval.")

    print(f"\nReports saved to: {OUTPUT_DIR.resolve()}")
    print("=" * 76)


if __name__ == "__main__":
    main()
