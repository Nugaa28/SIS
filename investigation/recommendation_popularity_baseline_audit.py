
from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/processed/processed_transactions_v3.csv"
)

OUTPUT_DIR = Path(
    "reports/ai_ml/recommendation/fpgrowth/evaluation"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("[1] LOADING DATA")

df = pd.read_csv(DATA_PATH, low_memory=False)

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

print(f"Rows: {len(df):,}")

print("\n[2] APPLYING ELIGIBILITY RULES")

eligible = df[
    df["business_category"].isin(
        ["regular_product", "special_product"]
    )
    & (df["Quantity"] > 0)
    & (df["UnitPrice"] > 0)
    & (df["is_cancellation"] == False)
    & df["CustomerID"].notna()
    & df["InvoiceNo"].notna()
    & df["StockCode"].notna()
].copy()

eligible = eligible[
    (eligible["InvoiceNo"].astype(str).str.strip() != "")
    & (eligible["StockCode"].astype(str).str.strip() != "")
]

print(f"Eligible rows: {len(eligible):,}")

print("\n[3] TEMPORAL TRAINING SPLIT")

invoice_dates = (
    eligible.groupby("InvoiceNo")["InvoiceDate"]
    .min()
)

cutoff = invoice_dates.quantile(0.80)

train_invoices = invoice_dates[
    invoice_dates < cutoff
].index

train = eligible[
    eligible["InvoiceNo"].isin(train_invoices)
].copy()

print(f"Training invoices: {len(train_invoices):,}")

print("\n[4] CALCULATING POPULARITY")

popularity = (
    train.groupby("StockCode")["InvoiceNo"]
    .nunique()
    .sort_values(ascending=False)
    .rename("invoice_count")
    .reset_index()
)

popularity["share_of_invoices"] = (
    popularity["invoice_count"]
    / train["InvoiceNo"].nunique()
)

popularity["cumulative_share"] = (
    popularity["share_of_invoices"].cumsum()
)

print("\nTOP 20 PRODUCTS")
print(popularity.head(20).to_string(index=False))

print("\n[5] CONCENTRATION ANALYSIS")

for n in [5, 9, 10, 20, 50, 100]:
    top_share = (
        popularity.head(n)["invoice_count"].sum()
        / train["InvoiceNo"].nunique()
    )

    print(
        f"Top {n:>3} products appear in "
        f"{top_share:.2%} of training invoices"
    )

print("\n[6] SAVING AUDIT")

output_path = OUTPUT_DIR / "popularity_distribution.csv"
popularity.to_csv(output_path, index=False)

print(f"Saved: {output_path}")
print("\nAudit completed.")
