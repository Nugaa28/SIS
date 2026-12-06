
from src.data_loader import load_dataset
from src.preprocessing import preprocess_retail

# Load dataset
df = load_dataset("data/raw/online_retail_II.xlsx")

# Preprocessing
data = preprocess_retail(df)

# Filter negative prices
negative_prices = data[
    data["is_negative_unit_price"]
].copy()

columns = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
    "_sis_revenue",
    "transaction_type"
]

print("\n========== NEGATIVE PRICE AUDIT ==========")
print(f"Total rows: {len(negative_prices):,}")

print("\n[1] NEGATIVE PRICE RECORDS")
print(negative_prices[columns].to_string(index=False))

print("\n[2] DESCRIPTION PROFILE")
print(
    negative_prices["Description"]
    .value_counts(dropna=False)
)

print("\n[3] INVOICE PROFILE")
print(
    negative_prices.groupby("InvoiceNo").agg(
        rows=("InvoiceNo", "size"),
        quantity=("Quantity", "sum"),
        revenue=("_sis_revenue", "sum")
    )
)

print("\n==========================================")
