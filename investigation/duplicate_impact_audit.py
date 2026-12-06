
from src.data_loader import load_dataset
from src.preprocessing import preprocess_retail
import pandas as pd


# =====================================================
# 1. LOAD DATA
# =====================================================

df = load_dataset("data/raw/online_retail_II.xlsx")
data = preprocess_retail(df)

if not df.index.equals(data.index):
    raise ValueError(
        "Raw and processed dataset indexes do not match. "
        "Duplicate impact calculation cannot continue."
    )


# =====================================================
# 2. EXACT DUPLICATE DETECTION
# =====================================================

print("\n" + "=" * 65)
print("              SIS DUPLICATE IMPACT AUDIT")
print("=" * 65)

# Exact duplicate means identical values across all original columns.
duplicate_mask = df.duplicated(keep="first")

# Identify additional copies, excluding the first occurrence.
duplicates_raw = df.loc[duplicate_mask].copy()
duplicates_processed = data.loc[duplicate_mask].copy()

total_rows = len(df)
duplicate_excess = int(duplicate_mask.sum())
remaining_rows = total_rows - duplicate_excess

print("\n[1] EXACT DUPLICATE SUMMARY")

print(f"Original rows                  : {total_rows:,}")
print(f"Duplicate excess rows           : {duplicate_excess:,}")
print(f"Rows after hypothetical removal: {remaining_rows:,}")

duplicate_percentage = (
    duplicate_excess / total_rows * 100
    if total_rows else 0
)

print(f"Duplicate percentage            : {duplicate_percentage:.4f}%")


# =====================================================
# 3. DUPLICATE GROUP FREQUENCY
# =====================================================

print("\n[2] DUPLICATE GROUP FREQUENCY")

# Hashing is used to identify identical row groups for diagnostics.
row_hashes = pd.util.hash_pandas_object(
    df,
    index=False
)

hash_counts = row_hashes.value_counts()

duplicate_groups = hash_counts[hash_counts > 1]

print(f"Exact duplicate groups           : {len(duplicate_groups):,}")
print(
    "Rows belonging to duplicate groups: "
    f"{duplicate_groups.sum():,}"
)

print("\nDuplicate group size distribution:")

if not duplicate_groups.empty:
    print(
        duplicate_groups.value_counts()
        .sort_index()
        .rename_axis("Occurrences per group")
        .to_string()
    )
else:
    print("No exact duplicate groups found.")


# =====================================================
# 4. DUPLICATE EXAMPLES
# =====================================================

print("\n[3] EXACT DUPLICATE EXAMPLES")

if duplicate_excess > 0:

    examples = df.loc[
        df.duplicated(keep=False)
    ].copy()

    examples["duplicate_group_size"] = (
        row_hashes.loc[examples.index]
        .map(hash_counts)
    )

    sort_columns = [
        col for col in [
            "InvoiceNo",
            "StockCode",
            "InvoiceDate"
        ]
        if col in examples.columns
    ]

    if sort_columns:
        examples = examples.sort_values(sort_columns)

    print(
        examples.head(30).to_string(index=False)
    )

else:
    print("No exact duplicates found.")


# =====================================================
# 5. FINANCIAL IMPACT
# =====================================================

print("\n[4] FINANCIAL IMPACT OF DUPLICATE EXCESS ROWS")

financial_metrics = [
    "gross_revenue",
    "return_value",
    "cancellation_value",
    "bad_debt_adjustment_value",
    "net_revenue",
    "net_revenue_after_bad_debt_adjustment",
    "_sis_revenue"
]

available_financial_metrics = [
    col for col in financial_metrics
    if col in duplicates_processed.columns
]

if available_financial_metrics:

    financial_impact = (
        duplicates_processed[available_financial_metrics]
        .sum()
    )

    for metric, value in financial_impact.items():
        print(f"{metric:40}: {value:,.2f}")

else:
    print("No financial metrics available.")


# =====================================================
# 6. IMPACT BY TRANSACTION TYPE
# =====================================================

print("\n[5] DUPLICATE IMPACT BY TRANSACTION TYPE")

if "transaction_type" in duplicates_processed.columns:

    aggregation = {
        "rows": ("InvoiceNo", "size")
    }

    quantity_metrics = [
        "Quantity",
        "gross_quantity",
        "return_quantity",
        "adjustment_quantity",
        "cancellation_quantity",
        "net_quantity"
    ]

    for col in quantity_metrics:
        if col in duplicates_processed.columns:
            aggregation[col] = (col, "sum")

    for col in available_financial_metrics:
        aggregation[col] = (col, "sum")

    if duplicate_excess > 0:
        transaction_impact = (
            duplicates_processed
            .groupby("transaction_type", dropna=False)
            .agg(**aggregation)
        )

        print(transaction_impact.to_string())

    else:
        print("No duplicate transaction impact.")

else:
    print("transaction_type column unavailable.")


# =====================================================
# 7. REPEATED INVOICE + STOCKCODE ANALYSIS
# =====================================================

print("\n[6] REPEATED INVOICE + STOCKCODE ANALYSIS")

required_group_columns = [
    "InvoiceNo",
    "StockCode"
]

if all(col in df.columns for col in required_group_columns):

    aggregation = {
        "rows": ("InvoiceNo", "size")
    }

    if "Quantity" in df.columns:
        aggregation["quantity_variants"] = (
            "Quantity",
            lambda x: x.nunique(dropna=False)
        )

    if "UnitPrice" in df.columns:
        aggregation["price_variants"] = (
            "UnitPrice",
            lambda x: x.nunique(dropna=False)
        )

    if "Description" in df.columns:
        aggregation["description_variants"] = (
            "Description",
            lambda x: x.nunique(dropna=False)
        )

    groups = (
        df.groupby(
            ["InvoiceNo", "StockCode"],
            dropna=False
        )
        .agg(**aggregation)
    )

    repeated = groups[groups["rows"] > 1]

    print(f"Repeated combinations: {len(repeated):,}")
    print(
        "Rows in repeated combinations: "
        f"{repeated['rows'].sum():,}"
    )

    print("\nTop 30 repeated combinations:")

    print(
        repeated.sort_values(
            "rows",
            ascending=False
        )
        .head(30)
        .to_string()
    )

else:
    print("Required grouping columns unavailable.")
    repeated = pd.DataFrame()


# =====================================================
# 8. DIFFERENT ATTRIBUTES INVESTIGATION
# =====================================================

print("\n[7] REPEATED COMBINATIONS WITH DIFFERENT ATTRIBUTES")

variant_columns = [
    col for col in [
        "quantity_variants",
        "price_variants",
        "description_variants"
    ]
    if col in repeated.columns
]

if variant_columns:

    varied_mask = (
        repeated[variant_columns] > 1
    ).any(axis=1)

    varied = repeated.loc[varied_mask]

    print(
        f"Groups with differing attributes: {len(varied):,}"
    )

    print("\nTop 30 varying combinations:")

    print(
        varied.sort_values(
            "rows",
            ascending=False
        )
        .head(30)
        .to_string()
    )

else:
    print("No attribute variation available.")


# =====================================================
# 9. DUPLICATE AUDIT SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("              DUPLICATE AUDIT SUMMARY")
print("=" * 65)

print(f"Original dataset rows : {total_rows:,}")
print(f"Exact duplicate excess: {duplicate_excess:,}")
print(f"Duplicate groups      : {len(duplicate_groups):,}")

print(
    f"Duplicate percentage : {duplicate_percentage:.4f}%"
)

print("\nIMPORTANT:")
print("- No rows have been deleted from the original dataset.")
print("- Financial impact represents hypothetical duplicate removal.")
print("- Repeated InvoiceNo + StockCode does not automatically")
print("  indicate an exact duplicate.")
print("- Deduplication policy requires further validation.")

print("\n" + "=" * 65)
print("           END OF DUPLICATE IMPACT AUDIT")
print("=" * 65)
