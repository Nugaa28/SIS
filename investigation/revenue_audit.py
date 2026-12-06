
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data_loader import load_dataset
from src.preprocessing import preprocess_retail


# Load Dataset 02
df = load_dataset("data/raw/online_retail_II.xlsx")

# Preprocessing
data = preprocess_retail(df)


print("\n===== REVENUE AUDIT =====")

# 1. Inspect negative prices
negative_price = data[
    data["UnitPrice"] < 0
]

print("\nNegative UnitPrice:")
print("Rows:", len(negative_price))
print("Revenue:", negative_price["_sis_revenue"].sum())

print(
    negative_price[
        ["InvoiceNo", "StockCode", "Quantity",
         "UnitPrice", "_sis_revenue"]
    ].head(10)
)


# 2. Inspect non-cancellation negative quantities
returns = data[
    data["is_return"]
]

print("\nNon-cancellation negative quantity:")
print("Rows:", len(returns))
print("Return value:", returns["return_value"].sum())
print("UnitPrice distribution:")
print(returns["UnitPrice"].describe())


# 3. Inspect negative quantity with zero price
zero_price_returns = returns[
    returns["UnitPrice"] == 0
]

print("\nZero-price negative quantity:")
print("Rows:", len(zero_price_returns))


# 4. Inspect StockCode B
code_b = data[
    data["StockCode"].astype(str).str.strip() == "B"
]

print("\nStockCode B:")
print(code_b[
    ["InvoiceNo", "Quantity", "UnitPrice",
     "_sis_revenue", "is_cancellation"]
].to_string(index=False))

print("\nTotal B revenue:", code_b["_sis_revenue"].sum())


# ==========================================
# 7. STOCKCODE B CONTEXT INVESTIGATION
# ==========================================

print("\n===== STOCKCODE B CONTEXT =====")

for invoice in code_b["InvoiceNo"].unique():

    invoice_data = data[
        data["InvoiceNo"] == invoice
    ]

    print(f"\nInvoice: {invoice}")

    print(
        invoice_data[
            [
                "InvoiceNo",
                "InvoiceDate",
                "StockCode",
                "Description",
                "Quantity",
                "UnitPrice",
                "CustomerID",
                "Country",
                "_sis_revenue"
            ]
        ].to_string(index=False)
    )


# ==========================================
# 8. BUSINESS ADJUSTMENT SUMMARY
# ==========================================

print("\n===== NEGATIVE PRICE SUMMARY =====")

print(
    data[data["UnitPrice"] < 0]
    .groupby("StockCode")
    .agg(
        rows=("StockCode", "size"),
        description=("Description", "first"),
        total_quantity=("Quantity", "sum"),
        total_adjustment=("_sis_revenue", "sum")
    )
    .to_string()
)
