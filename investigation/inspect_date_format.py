
from src.data_loader import load_dataset

df = load_dataset(
    "data/raw/online_retail_II.xlsx"
)

print("\n========== DATE INVESTIGATION ==========")

print("\n[1] DATE SAMPLE")
print(df["InvoiceDate"].head(10))

print("\n[2] DATE RANGE")
print("Minimum:", df["InvoiceDate"].min())
print("Maximum:", df["InvoiceDate"].max())

print("\n[3] INVALID DATES")
print(df["InvoiceDate"].isna().sum())

print("\n[4] YEAR DISTRIBUTION")
print(df["InvoiceDate"].dt.year.value_counts().sort_index())

print("\n[5] MONTH DISTRIBUTION")
print(df["InvoiceDate"].dt.month.value_counts().sort_index())

print("\n========================================")
