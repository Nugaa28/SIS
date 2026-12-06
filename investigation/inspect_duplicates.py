
from src.data_loader import load_dataset

df = load_dataset("data/raw/online_retail_II.xlsx")

print("\n========== DUPLICATE AUDIT ==========")

# 1. Exact duplicates
duplicate_mask = df.duplicated(keep=False)
exact_duplicate_rows = df[duplicate_mask].copy()

print("\n[1] EXACT DUPLICATES")
print(f"Rows involved : {len(exact_duplicate_rows):,}")
print(f"Rows to remove if deduplicated: {df.duplicated().sum():,}")

print("\nSample exact duplicates:")
print(
    exact_duplicate_rows
    .sort_values(["InvoiceNo", "StockCode"])
    .head(20)
    .to_string(index=False)
)

# 2. Duplicate groups
duplicate_groups = (
    df[df.duplicated(keep=False)]
    .groupby(list(df.columns), dropna=False)
    .size()
    .reset_index(name="occurrences")
    .sort_values("occurrences", ascending=False)
)

print("\n[2] DUPLICATE GROUPS")
print(f"Unique duplicate groups: {len(duplicate_groups):,}")
print(duplicate_groups.head(20).to_string(index=False))

# 3. Repeated invoice + stockcode
invoice_item_mask = df.duplicated(
    subset=["InvoiceNo", "StockCode"],
    keep=False
)

invoice_item_duplicates = df[invoice_item_mask].copy()

print("\n[3] REPEATED INVOICE + STOCKCODE")
print(f"Rows involved: {len(invoice_item_duplicates):,}")
print(
    invoice_item_duplicates[
        [
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
            "CustomerID"
        ]
    ]
    .sort_values(["InvoiceNo", "StockCode"])
    .head(30)
    .to_string(index=False)
)

# 4. Summary
print("\n[4] SUMMARY")
print(f"Total dataset rows: {len(df):,}")
print(f"Exact duplicate rows: {df.duplicated().sum():,}")
print(
    "Repeated invoice-item rows:",
    len(invoice_item_duplicates)
)

print("\n====================================")
