
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/processed_transactions_v3.csv"
)

OUTPUT_DIR = Path(
    "reports/ai_ml/recommendation/data_audit"
)

ALLOWED_CATEGORIES = [
    "regular_product",
    "special_product",
]

TRAIN_RATIO = 0.80


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_boolean(series):

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if normalized.isna().any():
        raise ValueError(
            "Unexpected values found in is_cancellation."
        )

    return normalized.astype(bool)


def print_section(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# LOAD DATA
# ============================================================

print_section("[1] LOADING DATA")

df = pd.read_csv(
    DATA_PATH,
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
    },
    parse_dates=["InvoiceDate"],
)

print(f"Original rows: {len(df):,}")
print(f"Columns: {list(df.columns)}")


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "business_category",
    "is_cancellation",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# NORMALIZE AUDIT FIELDS
# ============================================================

df["Quantity"] = pd.to_numeric(
    df["Quantity"],
    errors="coerce",
)

df["UnitPrice"] = pd.to_numeric(
    df["UnitPrice"],
    errors="coerce",
)

df["is_cancellation"] = normalize_boolean(
    df["is_cancellation"]
)

df["InvoiceNo"] = df["InvoiceNo"].str.strip()
df["StockCode"] = df["StockCode"].str.strip()


# ============================================================
# PRESERVE EDA-09 ELIGIBILITY RULES
# ============================================================

print_section("[2] APPLYING EDA-09 ELIGIBILITY RULES")

conditions = {
    "allowed_business_category": (
        df["business_category"].isin(ALLOWED_CATEGORIES)
    ),
    "positive_quantity": (
        df["Quantity"] > 0
    ),
    "positive_unit_price": (
        df["UnitPrice"] > 0
    ),
    "non_cancellation": (
        ~df["is_cancellation"].fillna(True)
    ),
    "non_null_customer": (
        df["CustomerID"].notna()
    ),
    "non_null_invoice": (
        df["InvoiceNo"].notna()
        & df["InvoiceNo"].ne("")
    ),
    "non_null_stockcode": (
        df["StockCode"].notna()
        & df["StockCode"].ne("")
    ),
}

eligible_mask = pd.Series(
    True,
    index=df.index,
)

filter_results = []

for condition_name, condition in conditions.items():

    eligible_mask &= condition

    filter_results.append({
        "filter_stage": condition_name,
        "remaining_rows": int(eligible_mask.sum()),
        "excluded_cumulative": int(
            len(df) - eligible_mask.sum()
        ),
    })

    print(
        f"{condition_name}: "
        f"{eligible_mask.sum():,} rows remaining"
    )

eligible = df.loc[eligible_mask].copy()

print(f"\nEligible sales rows: {len(eligible):,}")


# ============================================================
# BUILD CUSTOMER-INVOICE-PRODUCT PAIRS
# ============================================================

print_section("[3] BUILDING INVOICE PRODUCT PAIRS")

eligible["Revenue"] = (
    eligible["Quantity"] * eligible["UnitPrice"]
)

# One row per distinct invoice-product pair.
# Repeated rows for the same product in an invoice
# are aggregated, not counted as separate basket items.

invoice_product = (
    eligible.groupby(
        ["InvoiceNo", "StockCode"],
        as_index=False,
        dropna=False,
    )
    .agg(
        CustomerID=("CustomerID", "first"),
        InvoiceDate=("InvoiceDate", "min"),
        Description=("Description", "first"),
        business_category=("business_category", "first"),
        Quantity=("Quantity", "sum"),
        Revenue=("Revenue", "sum"),
        source_rows=("StockCode", "size"),
        customer_count=("CustomerID", "nunique"),
    )
)

print(
    f"Eligible transaction rows : {len(eligible):,}"
)

print(
    f"Unique invoice-product pairs: {len(invoice_product):,}"
)

print(
    f"Unique invoices             : "
    f"{invoice_product['InvoiceNo'].nunique():,}"
)

print(
    f"Unique products             : "
    f"{invoice_product['StockCode'].nunique():,}"
)

print(
    f"Unique customers            : "
    f"{invoice_product['CustomerID'].nunique():,}"
)


# ============================================================
# INVOICE BASKET AUDIT
# ============================================================

print_section("[4] INVOICE BASKET AUDIT")

invoice_baskets = (
    invoice_product.groupby("InvoiceNo")
    .agg(
        CustomerID=("CustomerID", "first"),
        customer_count=("CustomerID", "nunique"),
        InvoiceDate=("InvoiceDate", "min"),
        product_count=("StockCode", "nunique"),
        total_quantity=("Quantity", "sum"),
        total_revenue=("Revenue", "sum"),
        source_pair_count=("StockCode", "size"),
    )
    .reset_index()
)

basket_sizes = invoice_baskets["product_count"]

basket_summary = pd.DataFrame([
    {
        "total_invoices": len(invoice_baskets),
        "total_customers": invoice_baskets["CustomerID"].nunique(),
        "total_products": invoice_product["StockCode"].nunique(),
        "mean_products_per_invoice": basket_sizes.mean(),
        "median_products_per_invoice": basket_sizes.median(),
        "min_products_per_invoice": basket_sizes.min(),
        "max_products_per_invoice": basket_sizes.max(),
        "single_product_invoices": int((basket_sizes == 1).sum()),
        "multi_product_invoices": int((basket_sizes > 1).sum()),
        "single_product_invoice_pct": (
            (basket_sizes == 1).mean() * 100
        ),
        "multi_product_invoice_pct": (
            (basket_sizes > 1).mean() * 100
        ),
        "invoices_with_multiple_customers": int(
            (invoice_baskets["customer_count"] > 1).sum()
        ),
        "invoices_missing_date": int(
            invoice_baskets["InvoiceDate"].isna().sum()
        ),
    }
])

print(basket_summary.to_string(index=False))

print("\nBasket size distribution:")

basket_distribution = (
    invoice_baskets["product_count"]
    .value_counts()
    .sort_index()
    .rename_axis("products_per_invoice")
    .reset_index(name="invoice_count")
)

basket_distribution["percentage"] = (
    basket_distribution["invoice_count"]
    / len(invoice_baskets)
    * 100
)

print(
    basket_distribution.head(20).to_string(index=False)
)


# ============================================================
# PRODUCT SUPPORT AUDIT
# ============================================================

print_section("[5] PRODUCT SUPPORT AUDIT")

total_invoices = invoice_baskets["InvoiceNo"].nunique()

product_support = (
    invoice_product.groupby("StockCode")
    .agg(
        Description=("Description", "first"),
        business_category=("business_category", "first"),
        invoice_count=("InvoiceNo", "nunique"),
        customer_count=("CustomerID", "nunique"),
        total_quantity=("Quantity", "sum"),
        total_revenue=("Revenue", "sum"),
    )
    .reset_index()
)

product_support["invoice_support"] = (
    product_support["invoice_count"] / total_invoices
)

product_support = product_support.sort_values(
    "invoice_count",
    ascending=False,
)

print(f"Unique products: {len(product_support):,}")

print("\nTop 20 products by invoice frequency:")

print(
    product_support.head(20).to_string(index=False)
)

support_thresholds = []

for minimum_support in [2, 5, 10, 20, 50, 100]:

    count = int(
        (product_support["invoice_count"] >= minimum_support).sum()
    )

    support_thresholds.append({
        "minimum_invoice_count": minimum_support,
        "products_meeting_threshold": count,
        "percentage_of_catalog": (
            count / len(product_support) * 100
        ),
    })

support_threshold_df = pd.DataFrame(
    support_thresholds
)


# ============================================================
# CUSTOMER ACTIVITY AUDIT
# ============================================================

print_section("[6] CUSTOMER ACTIVITY AUDIT")

customer_activity = (
    invoice_product.groupby("CustomerID")
    .agg(
        invoice_count=("InvoiceNo", "nunique"),
        unique_products=("StockCode", "nunique"),
        total_quantity=("Quantity", "sum"),
        total_revenue=("Revenue", "sum"),
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
    )
    .reset_index()
)

customer_activity["repeat_customer"] = (
    customer_activity["invoice_count"] > 1
)

customer_summary = pd.DataFrame([
    {
        "total_customers": len(customer_activity),
        "single_invoice_customers": int(
            (customer_activity["invoice_count"] == 1).sum()
        ),
        "repeat_customers": int(
            (customer_activity["invoice_count"] > 1).sum()
        ),
        "repeat_customer_pct": (
            (customer_activity["invoice_count"] > 1).mean()
            * 100
        ),
        "mean_invoices_per_customer": (
            customer_activity["invoice_count"].mean()
        ),
        "median_invoices_per_customer": (
            customer_activity["invoice_count"].median()
        ),
        "mean_unique_products_per_customer": (
            customer_activity["unique_products"].mean()
        ),
        "median_unique_products_per_customer": (
            customer_activity["unique_products"].median()
        ),
    }
])

print(customer_summary.to_string(index=False))


# ============================================================
# TEMPORAL SPLIT AUDIT
# ============================================================

print_section("[7] TEMPORAL TRAIN-TEST FEASIBILITY")

dated_invoices = invoice_baskets.dropna(
    subset=["InvoiceDate"]
).copy()

dated_invoices = dated_invoices.sort_values(
    "InvoiceDate"
)

unique_dates = sorted(
    dated_invoices["InvoiceDate"].drop_duplicates()
)

if len(unique_dates) < 2:
    raise ValueError(
        "Not enough distinct invoice dates for temporal split."
    )

date_split_index = int(
    len(unique_dates) * TRAIN_RATIO
)

date_split_index = min(
    max(date_split_index, 1),
    len(unique_dates) - 1,
)

cutoff_date = unique_dates[date_split_index]

train_invoices = dated_invoices[
    dated_invoices["InvoiceDate"] < cutoff_date
]

test_invoices = dated_invoices[
    dated_invoices["InvoiceDate"] >= cutoff_date
]

train_pairs = invoice_product[
    invoice_product["InvoiceNo"].isin(
        train_invoices["InvoiceNo"]
    )
]

test_pairs = invoice_product[
    invoice_product["InvoiceNo"].isin(
        test_invoices["InvoiceNo"]
    )
]

train_products = set(train_pairs["StockCode"].unique())
test_products = set(test_pairs["StockCode"].unique())

train_customers = set(train_pairs["CustomerID"].unique())
test_customers = set(test_pairs["CustomerID"].unique())

unseen_test_products = test_products - train_products
unseen_test_customers = test_customers - train_customers

temporal_summary = pd.DataFrame([
    {
        "cutoff_date": cutoff_date,
        "train_invoices": len(train_invoices),
        "test_invoices": len(test_invoices),
        "train_products": len(train_products),
        "test_products": len(test_products),
        "train_customers": len(train_customers),
        "test_customers": len(test_customers),
        "unseen_test_products": len(unseen_test_products),
        "unseen_test_customers": len(unseen_test_customers),
        "unseen_test_product_pct": (
            len(unseen_test_products) / len(test_products) * 100
            if test_products else 0
        ),
        "unseen_test_customer_pct": (
            len(unseen_test_customers) / len(test_customers) * 100
            if test_customers else 0
        ),
        "train_start": train_invoices["InvoiceDate"].min(),
        "train_end": train_invoices["InvoiceDate"].max(),
        "test_start": test_invoices["InvoiceDate"].min(),
        "test_end": test_invoices["InvoiceDate"].max(),
    }
])

print(temporal_summary.to_string(index=False))


# ============================================================
# MONTHLY TRANSACTION ACTIVITY
# ============================================================

print_section("[8] MONTHLY TRANSACTION ACTIVITY")

monthly_activity = (
    dated_invoices.assign(
        month=dated_invoices["InvoiceDate"].dt.to_period("M").astype(str)
    )
    .groupby("month")
    .agg(
        invoice_count=("InvoiceNo", "nunique"),
        customer_count=("CustomerID", "nunique"),
        product_count=("product_count", "sum"),
        revenue=("total_revenue", "sum"),
    )
    .reset_index()
)

print(monthly_activity.to_string(index=False))


# ============================================================
# SAVE REPORTS
# ============================================================

print_section("[9] SAVING AUDIT REPORTS")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

pd.DataFrame(filter_results).to_csv(
    OUTPUT_DIR / "eligibility_filter_audit.csv",
    index=False,
)

invoice_product.to_csv(
    OUTPUT_DIR / "invoice_product_pairs.csv",
    index=False,
)

invoice_baskets.to_csv(
    OUTPUT_DIR / "invoice_baskets.csv",
    index=False,
)

basket_summary.to_csv(
    OUTPUT_DIR / "basket_summary.csv",
    index=False,
)

basket_distribution.to_csv(
    OUTPUT_DIR / "basket_size_distribution.csv",
    index=False,
)

product_support.to_csv(
    OUTPUT_DIR / "product_support.csv",
    index=False,
)

support_threshold_df.to_csv(
    OUTPUT_DIR / "product_support_thresholds.csv",
    index=False,
)

customer_activity.to_csv(
    OUTPUT_DIR / "customer_activity.csv",
    index=False,
)

customer_summary.to_csv(
    OUTPUT_DIR / "customer_activity_summary.csv",
    index=False,
)

temporal_summary.to_csv(
    OUTPUT_DIR / "temporal_split_audit.csv",
    index=False,
)

monthly_activity.to_csv(
    OUTPUT_DIR / "monthly_activity.csv",
    index=False,
)


# ============================================================
# COMPLETION
# ============================================================

print_section("[10] AUDIT COMPLETED")

print(f"Eligible sales rows : {len(eligible):,}")
print(f"Unique invoices     : {len(invoice_baskets):,}")
print(f"Unique products     : {len(product_support):,}")
print(f"Unique customers    : {len(customer_activity):,}")

print(f"\nOutput directory: {OUTPUT_DIR}")
