
from src.data_loader import load_dataset
from src.preprocessing import preprocess_retail

import pandas as pd


# Load and preprocess
df = load_dataset(
    "data/raw/online_retail_II.xlsx"
)

data = preprocess_retail(df)


# Extract return transactions
returns = data[
    data["is_return"]
].copy()


print("\n========== RETURN INVESTIGATION ==========")

print("\n[1] RETURN SUMMARY")

print(f"Total rows: {len(returns):,}")

print(
    "Quantity sum:",
    returns["Quantity"].sum()
)

print(
    "UnitPrice sum:",
    returns["UnitPrice"].sum()
)

print(
    "Revenue sum:",
    returns["_sis_revenue"].sum()
)

print(
    "Return value:",
    returns["return_value"].sum()
)


print("\n[2] UNIT PRICE DISTRIBUTION")

print(
    returns["UnitPrice"].describe()
)

print(
    returns["UnitPrice"].value_counts().head(20)
)


print("\n[3] REVENUE DISTRIBUTION")

print(
    returns["_sis_revenue"].describe()
)


print("\n[4] NON-ZERO REVENUE RETURNS")

nonzero = returns[
    returns["_sis_revenue"] != 0
]

print(f"Non-zero rows: {len(nonzero):,}")

print(
    nonzero[
        [
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "UnitPrice",
            "_sis_revenue",
            "transaction_type"
        ]
    ].head(30).to_string(index=False)
)


print("\n[5] RETURN BY INVOICE")

print(
    returns.groupby("InvoiceNo").agg(
        rows=("InvoiceNo", "size"),
        quantity=("Quantity", "sum"),
        revenue=("_sis_revenue", "sum")
    ).head(20)
)


print("\n==========================================")

print("\n[6] RETURN PRODUCT PROFILE")

print(
    returns.groupby(
        ["StockCode", "Description"],
        dropna=False
    ).agg(
        rows=("InvoiceNo", "size"),
        quantity=("Quantity", "sum"),
        first_date=("InvoiceDate", "min"),
        last_date=("InvoiceDate", "max")
    ).sort_values(
        "rows",
        ascending=False
    ).head(30).to_string()
)


print("\n[7] RETURN SAMPLE")

columns = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country"
]

print(
    returns[columns]
    .head(50)
    .to_string(index=False)
)


print("\n[8] RETURN BY DESCRIPTION")

print(
    returns.groupby(
        "Description",
        dropna=False
    ).agg(
        rows=("InvoiceNo", "size"),
        quantity=("Quantity", "sum")
    ).sort_values(
        "rows",
        ascending=False
    ).head(30).to_string()
)