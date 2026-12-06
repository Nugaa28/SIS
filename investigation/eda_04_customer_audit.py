
from pathlib import Path

import pandas as pd


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "processed_transactions_v3.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "eda"
    / "customer"
    / "tables"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


PRODUCT_CATEGORIES = [
    "regular_product",
    "special_product"
]


# ==========================================================
# 2. LOAD DATA
# ==========================================================

def load_data():

    print("\n[1] LOADING DATA")

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False
    )

    print(f"Total rows: {len(df):,}")

    return df


# ==========================================================
# 3. CUSTOMER ID QUALITY AUDIT
# ==========================================================

def audit_customer_ids(df):

    print("\n[2] CUSTOMER ID QUALITY AUDIT")

    data = df.copy()

    data["Quantity"] = pd.to_numeric(
        data["Quantity"],
        errors="coerce"
    )

    data["UnitPrice"] = pd.to_numeric(
        data["UnitPrice"],
        errors="coerce"
    )

    data["business_category"] = (
        data["business_category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Match eligible product sales definition
    if "is_cancellation" in data.columns:

        cancellation = (
            data["is_cancellation"]
            .astype("string")
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes"])
        )

    else:

        cancellation = (
            data["InvoiceNo"]
            .astype("string")
            .str.upper()
            .str.startswith("C", na=False)
        )

    eligible = (
        data["business_category"].isin(
            PRODUCT_CATEGORIES
        )
        & (data["Quantity"] > 0)
        & (data["UnitPrice"] > 0)
        & (~cancellation)
        & data["StockCode"].notna()
    )

    sales = data.loc[eligible].copy()

    sales["revenue"] = (
        sales["Quantity"] * sales["UnitPrice"]
    )

    # Customer ID availability
    valid_customer = (
        sales["CustomerID"].notna()
    )

    total_rows = len(sales)

    valid_rows = int(valid_customer.sum())

    missing_rows = (
        total_rows - valid_rows
    )

    valid_revenue = (
        sales.loc[
            valid_customer,
            "revenue"
        ].sum()
    )

    missing_revenue = (
        sales.loc[
            ~valid_customer,
            "revenue"
        ].sum()
    )

    total_revenue = sales["revenue"].sum()

    unique_customers = (
        sales.loc[
            valid_customer,
            "CustomerID"
        ].nunique()
    )

    summary = pd.DataFrame([

        {
            "metric": "eligible_sales_rows",
            "value": total_rows
        },

        {
            "metric": "valid_customer_id_rows",
            "value": valid_rows
        },

        {
            "metric": "missing_customer_id_rows",
            "value": missing_rows
        },

        {
            "metric": "valid_customer_id_pct",
            "value": (
                valid_rows / total_rows * 100
                if total_rows else 0
            )
        },

        {
            "metric": "missing_customer_id_pct",
            "value": (
                missing_rows / total_rows * 100
                if total_rows else 0
            )
        },

        {
            "metric": "unique_customers",
            "value": unique_customers
        },

        {
            "metric": "revenue_with_customer_id",
            "value": valid_revenue
        },

        {
            "metric": "revenue_without_customer_id",
            "value": missing_revenue
        },

        {
            "metric": "total_eligible_product_revenue",
            "value": total_revenue
        },

        {
            "metric": "revenue_without_customer_id_pct",
            "value": (
                missing_revenue / total_revenue * 100
                if total_revenue else 0
            )
        }

    ])

    print("\nCUSTOMER ID SUMMARY")

    print(
        summary.to_string(index=False)
    )

    summary.to_csv(
        OUTPUT_DIR / "customer_id_audit.csv",
        index=False
    )

    # Customer-level row distribution
    customer_distribution = (
        sales.loc[valid_customer]
        .groupby("CustomerID")
        .agg(
            transaction_lines=("InvoiceNo", "size"),
            invoice_count=("InvoiceNo", "nunique"),
            total_quantity=("Quantity", "sum"),
            total_revenue=("revenue", "sum")
        )
        .reset_index()
        .sort_values(
            "total_revenue",
            ascending=False
        )
    )

    customer_distribution.to_csv(
        OUTPUT_DIR / "customer_basic_distribution.csv",
        index=False
    )

    print(
        "\nCustomer distribution exported."
    )

    return summary, customer_distribution


# ==========================================================
# 4. MAIN
# ==========================================================

def main():

    print("\n" + "=" * 65)
    print("          SIS EDA-04: CUSTOMER DATA AUDIT")
    print("=" * 65)

    df = load_data()

    audit_customer_ids(df)

    print("\n" + "=" * 65)
    print("CUSTOMER AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
