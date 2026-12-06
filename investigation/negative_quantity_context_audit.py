
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_dataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/online_retail_II.xlsx"
OUTPUT_DIR = Path("reports/investigation")

SPECIAL_STOCKCODES = ["M", "D", "POST"]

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
    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    return values.replace(
        [np.inf, -np.inf],
        np.nan
    )


def normalize_string(series):
    return (
        series.astype("string")
        .str.strip()
        .replace("", pd.NA)
    )


def save_csv(df, filename):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False
    )

    print(f"Saved: {path}")


# ============================================================
# 3. PREPARE DATA
# ============================================================

def prepare_data(df):

    validate_columns(df)

    data = df.copy()

    # Preserve original row position for traceability.
    data.insert(
        0,
        "source_row",
        np.arange(len(data))
    )

    data["InvoiceNo"] = normalize_string(
        data["InvoiceNo"]
    )

    data["StockCode"] = normalize_string(
        data["StockCode"]
    )

    data["Description"] = normalize_string(
        data["Description"]
    )

    data["Quantity"] = safe_numeric(
        data["Quantity"]
    )

    data["UnitPrice"] = safe_numeric(
        data["UnitPrice"]
    )

    if "InvoiceDate" in data.columns:
        data["InvoiceDate"] = pd.to_datetime(
            data["InvoiceDate"],
            errors="coerce"
        )

    data["is_cancellation_prefix"] = (
        data["InvoiceNo"]
        .str.upper()
        .str.startswith("C", na=False)
    )

    data["line_value_diagnostic"] = (
        data["Quantity"] * data["UnitPrice"]
    )

    return data


# ============================================================
# 4. INVESTIGATE ZERO-PRICE NEGATIVE QUANTITY
# ============================================================

def investigate_zero_price_candidates(data):

    candidates = data.loc[
        data["Quantity"].lt(0)
        & data["UnitPrice"].eq(0)
        & ~data["is_cancellation_prefix"]
    ].copy()

    print("\n[1] ZERO-PRICE NEGATIVE QUANTITY")
    print(f"Candidate rows: {len(candidates):,}")

    # --------------------------------------------------------
    # Invoice-level context
    # --------------------------------------------------------

    invoice_context = (
        data.loc[data["InvoiceNo"].notna()]
        .groupby("InvoiceNo", dropna=False)
        .agg(
            invoice_line_count=("source_row", "size"),

            positive_quantity_lines=(
                "Quantity",
                lambda x: int((x > 0).sum())
            ),

            negative_quantity_lines=(
                "Quantity",
                lambda x: int((x < 0).sum())
            ),

            zero_quantity_lines=(
                "Quantity",
                lambda x: int((x == 0).sum())
            ),

            invoice_quantity_total=(
                "Quantity",
                "sum"
            ),

            invoice_line_value_diagnostic=(
                "line_value_diagnostic",
                "sum"
            ),

            invoice_stockcode_count=(
                "StockCode",
                "nunique"
            ),

            invoice_customer_count=(
                "CustomerID",
                "nunique"
            ) if "CustomerID" in data.columns
            else ("InvoiceNo", "size"),
        )
        .reset_index()
    )

    candidates = candidates.merge(
        invoice_context,
        on="InvoiceNo",
        how="left",
        validate="many_to_one"
    )

    candidates["has_positive_lines_in_invoice"] = (
        candidates["positive_quantity_lines"] > 0
    )

    candidates["invoice_context"] = np.select(
        [
            candidates["has_positive_lines_in_invoice"],
            candidates["invoice_line_count"] == 1,
        ],
        [
            "invoice_contains_positive_quantity",
            "single_line_invoice",
        ],
        default="invoice_without_positive_quantity"
    )

    # --------------------------------------------------------
    # Candidate summary by StockCode
    # --------------------------------------------------------

    stockcode_summary = (
        candidates.assign(
            stockcode_audit=(
                candidates["StockCode"]
                .fillna("[MISSING STOCKCODE]")
            )
        )
        .groupby(
            "stockcode_audit",
            dropna=False
        )
        .agg(
            rows=("source_row", "size"),
            total_quantity=("Quantity", "sum"),
            invoice_count=("InvoiceNo", "nunique"),
            description_count=("Description", "nunique"),
            missing_description_rows=(
                "Description",
                lambda x: int(x.isna().sum())
            ),
            affected_customers=(
                "CustomerID",
                "nunique"
            ) if "CustomerID" in candidates.columns
            else ("InvoiceNo", "nunique"),
        )
        .reset_index()
        .sort_values(
            ["rows", "stockcode_audit"],
            ascending=[False, True]
        )
    )

    # --------------------------------------------------------
    # Candidate summary by invoice context
    # --------------------------------------------------------

    context_summary = (
        candidates.groupby(
            "invoice_context",
            dropna=False
        )
        .agg(
            rows=("source_row", "size"),
            invoice_count=("InvoiceNo", "nunique"),
            total_quantity=("Quantity", "sum"),
            missing_description_rows=(
                "Description",
                lambda x: int(x.isna().sum())
            )
        )
        .reset_index()
    )

    save_csv(
        candidates,
        "zero_price_negative_quantity_context.csv"
    )

    save_csv(
        stockcode_summary,
        "zero_price_negative_quantity_by_stockcode.csv"
    )

    save_csv(
        context_summary,
        "zero_price_negative_quantity_by_invoice_context.csv"
    )

    print("\nInvoice context distribution:")
    print(context_summary.to_string(index=False))

    return candidates


# ============================================================
# 5. INVESTIGATE CANCELLATION PREFIX EXCEPTIONS
# ============================================================

def investigate_cancellation_exceptions(data):

    cancellation_rows = data.loc[
        data["is_cancellation_prefix"]
    ].copy()

    exceptions = cancellation_rows.loc[
        cancellation_rows["Quantity"].isna()
        | cancellation_rows["Quantity"].ge(0)
    ].copy()

    print("\n[2] CANCELLATION PREFIX EXCEPTIONS")
    print(f"Total C-prefix rows: {len(cancellation_rows):,}")
    print(f"Non-negative/missing quantity rows: {len(exceptions):,}")

    save_csv(
        exceptions,
        "cancellation_prefix_nonnegative_quantity.csv"
    )

    if not exceptions.empty:
        print("\nException details:")
        print(
            exceptions[
                [
                    col for col in [
                        "source_row",
                        "InvoiceNo",
                        "StockCode",
                        "Description",
                        "Quantity",
                        "UnitPrice",
                        "line_value_diagnostic",
                    ]
                    if col in exceptions.columns
                ]
            ].to_string(index=False)
        )

    return exceptions


# ============================================================
# 6. INVESTIGATE SPECIAL STOCKCODES
# ============================================================

def investigate_special_stockcodes(data):

    special = data.loc[
        data["StockCode"]
        .str.upper()
        .isin(SPECIAL_STOCKCODES)
    ].copy()

    special["stockcode_normalized"] = (
        special["StockCode"].str.upper()
    )

    special_summary = (
        special.groupby(
            "stockcode_normalized",
            dropna=False
        )
        .agg(
            rows=("source_row", "size"),

            total_quantity=("Quantity", "sum"),

            negative_quantity_rows=(
                "Quantity",
                lambda x: int((x < 0).sum())
            ),

            positive_quantity_rows=(
                "Quantity",
                lambda x: int((x > 0).sum())
            ),

            zero_quantity_rows=(
                "Quantity",
                lambda x: int((x == 0).sum())
            ),

            cancellation_rows=(
                "is_cancellation_prefix",
                "sum"
            ),

            invoice_count=("InvoiceNo", "nunique"),

            average_unit_price=("UnitPrice", "mean"),

            line_value_diagnostic=(
                "line_value_diagnostic",
                "sum"
            ),
        )
        .reset_index()
        .sort_values("stockcode_normalized")
    )

    print("\n[3] SPECIAL STOCKCODE PROFILE")

    print(
        special_summary.to_string(index=False)
    )

    save_csv(
        special,
        "special_stockcode_detail.csv"
    )

    save_csv(
        special_summary,
        "special_stockcode_summary.csv"
    )

    return special_summary


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("       SIS NEGATIVE QUANTITY CONTEXT AUDIT")
    print("=" * 65)

    print("\nLoading dataset...")

    df = load_dataset(DATA_PATH)

    print(f"Dataset rows: {len(df):,}")

    data = prepare_data(df)

    zero_price_candidates = (
        investigate_zero_price_candidates(data)
    )

    cancellation_exceptions = (
        investigate_cancellation_exceptions(data)
    )

    special_summary = (
        investigate_special_stockcodes(data)
    )

    print("\n" + "=" * 65)
    print("AUDIT COMPLETED")
    print("=" * 65)

    print(
        f"Zero-price negative quantity candidates: "
        f"{len(zero_price_candidates):,}"
    )

    print(
        f"Cancellation prefix exceptions: "
        f"{len(cancellation_exceptions):,}"
    )

    print(
        f"Special StockCode categories: "
        f"{len(special_summary):,}"
    )

    print(
        "\nNote: This audit identifies patterns and context."
    )

    print(
        "It does not automatically confirm business meaning."
    )

    print("=" * 65)


if __name__ == "__main__":
    main()
