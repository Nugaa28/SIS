
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

TRANSACTIONS_PATH = (
    ROOT_DIR / "data/processed/processed_transactions_v3.csv"
)

ASSIGNMENTS_PATH = (
    ROOT_DIR
    / "reports/eda/customer/clustering/profiling/"
    / "customer_cluster_assignments.csv"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "reports/eda/customer/clustering/business_intelligence"
)

CLUSTER_COLUMN = "log_robust_k4"

ELIGIBLE_CATEGORIES = [
    "regular_product",
    "special_product",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    print("\n[1] LOADING DATA")

    transactions = pd.read_csv(
        TRANSACTIONS_PATH,
        low_memory=False,
    )

    assignments = pd.read_csv(
        ASSIGNMENTS_PATH
    )

    required_transaction_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "UnitPrice",
        "CustomerID",
        "InvoiceDate",
        "business_category",
        "is_cancellation",
    ]

    required_assignment_columns = [
        "CustomerID",
        CLUSTER_COLUMN,
    ]

    missing_transactions = (
        set(required_transaction_columns)
        - set(transactions.columns)
    )

    missing_assignments = (
        set(required_assignment_columns)
        - set(assignments.columns)
    )

    if missing_transactions:
        raise ValueError(
            f"Missing transaction columns: {missing_transactions}"
        )

    if missing_assignments:
        raise ValueError(
            f"Missing assignment columns: {missing_assignments}"
        )

    # Normalize data types.
    transactions["CustomerID"] = pd.to_numeric(
        transactions["CustomerID"],
        errors="coerce",
    )

    assignments["CustomerID"] = pd.to_numeric(
        assignments["CustomerID"],
        errors="coerce",
    )

    transactions["Quantity"] = pd.to_numeric(
        transactions["Quantity"],
        errors="coerce",
    )

    transactions["UnitPrice"] = pd.to_numeric(
        transactions["UnitPrice"],
        errors="coerce",
    )

    transactions["InvoiceDate"] = pd.to_datetime(
        transactions["InvoiceDate"],
        errors="coerce",
    )

    # Validate customer assignments.
    if transactions["CustomerID"].dropna().duplicated().all():
        # Transaction data naturally contains repeated CustomerID.
        pass

    if assignments["CustomerID"].isna().any():
        raise ValueError(
            "Missing CustomerID in assignments."
        )

    if assignments["CustomerID"].duplicated().any():
        raise ValueError(
            "Duplicate CustomerID in assignments."
        )

    if assignments[CLUSTER_COLUMN].isna().any():
        raise ValueError(
            "Missing cluster assignments."
        )

    print(f"Transaction rows: {len(transactions):,}")
    print(f"Assigned customers: {len(assignments):,}")

    return transactions, assignments


# ============================================================
# PREPARE ELIGIBLE SALES
# ============================================================

def prepare_sales(transactions, assignments):
    print("\n[2] PREPARING ELIGIBLE PRODUCT SALES")

    sales_mask = (
        transactions["business_category"].isin(
            ELIGIBLE_CATEGORIES
        )
        & (transactions["Quantity"] > 0)
        & (transactions["UnitPrice"] > 0)
        & (~transactions["is_cancellation"].fillna(True))
        & transactions["CustomerID"].notna()
        & transactions["InvoiceNo"].notna()
        & transactions["StockCode"].notna()
    )

    sales = transactions.loc[sales_mask].copy()

    sales["revenue"] = (
        sales["Quantity"] * sales["UnitPrice"]
    )

    # Match eligible sales with customer cluster assignments.
    sales = sales.merge(
        assignments[["CustomerID", CLUSTER_COLUMN]],
        on="CustomerID",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched_rows = int(
        (sales["_merge"] != "both").sum()
    )

    if unmatched_rows > 0:
        raise ValueError(
            f"{unmatched_rows:,} eligible sales rows "
            "do not have a customer cluster assignment."
        )

    sales = sales.drop(columns=["_merge"])

    if sales.empty:
        raise ValueError(
            "No eligible assigned sales found."
        )

    if not np.isfinite(sales["revenue"]).all():
        raise ValueError(
            "Invalid revenue values detected."
        )

    if (sales["revenue"] <= 0).any():
        raise ValueError(
            "Non-positive revenue detected."
        )

    print(f"Eligible sales rows: {len(sales):,}")
    print(
        f"Customers represented: "
        f"{sales['CustomerID'].nunique():,}"
    )
    print(f"Unmatched eligible rows: {unmatched_rows:,}")
    print(
        f"Eligible revenue: "
        f"{sales['revenue'].sum():,.2f}"
    )

    return sales


# ============================================================
# CUSTOMER AND CLUSTER REVENUE
# ============================================================

def analyze_revenue(sales):
    print("\n[3] ANALYZING REVENUE CONTRIBUTION")

    customer_revenue = (
        sales.groupby(
            ["CustomerID", CLUSTER_COLUMN],
            as_index=False,
        )
        .agg(
            revenue=("revenue", "sum"),
            invoice_count=("InvoiceNo", "nunique"),
            quantity=("Quantity", "sum"),
            sales_lines=("StockCode", "count"),
        )
    )

    customer_revenue["revenue_per_invoice"] = (
        customer_revenue["revenue"]
        / customer_revenue["invoice_count"]
    )

    cluster_summary = (
        customer_revenue.groupby(CLUSTER_COLUMN)
        .agg(
            customer_count=("CustomerID", "nunique"),
            total_revenue=("revenue", "sum"),
            invoice_count=("invoice_count", "sum"),
            total_quantity=("quantity", "sum"),
            sales_lines=("sales_lines", "sum"),
            mean_customer_revenue=("revenue", "mean"),
            median_customer_revenue=("revenue", "median"),
            mean_customer_frequency=("invoice_count", "mean"),
            median_customer_frequency=("invoice_count", "median"),
            mean_customer_aov=("revenue_per_invoice", "mean"),
            median_customer_aov=("revenue_per_invoice", "median"),
        )
        .reset_index()
        .rename(
            columns={CLUSTER_COLUMN: "cluster"}
        )
    )

    total_revenue = cluster_summary["total_revenue"].sum()
    total_customers = cluster_summary["customer_count"].sum()

    cluster_summary["revenue_percentage"] = (
        cluster_summary["total_revenue"]
        / total_revenue
        * 100
    )

    cluster_summary["customer_percentage"] = (
        cluster_summary["customer_count"]
        / total_customers
        * 100
    )

    cluster_summary["revenue_per_customer"] = (
        cluster_summary["total_revenue"]
        / cluster_summary["customer_count"]
    )

    cluster_summary["revenue_share_vs_customer_share"] = (
        cluster_summary["revenue_percentage"]
        / cluster_summary["customer_percentage"]
    )

    return customer_revenue, cluster_summary


# ============================================================
# PRODUCT PREFERENCE
# ============================================================

def analyze_products(sales):
    print("\n[4] ANALYZING PRODUCT PREFERENCE")

    product_summary = (
        sales.groupby(
            [
                CLUSTER_COLUMN,
                "StockCode",
                "Description",
            ],
            dropna=False,
        )
        .agg(
            quantity=("Quantity", "sum"),
            revenue=("revenue", "sum"),
            invoice_count=("InvoiceNo", "nunique"),
            customer_count=("CustomerID", "nunique"),
        )
        .reset_index()
        .rename(
            columns={CLUSTER_COLUMN: "cluster"}
        )
    )

    product_summary["revenue_rank"] = (
        product_summary.groupby("cluster")["revenue"]
        .rank(
            method="dense",
            ascending=False,
        )
    )

    top_products = (
        product_summary[
            product_summary["revenue_rank"] <= 10
        ]
        .sort_values(
            ["cluster", "revenue_rank"]
        )
    )

    return product_summary, top_products


# ============================================================
# TRANSACTION BEHAVIOR
# ============================================================

def analyze_transaction_behavior(sales):
    print("\n[5] ANALYZING TRANSACTION BEHAVIOR")

    invoice_data = (
        sales.groupby(
            [
                CLUSTER_COLUMN,
                "CustomerID",
                "InvoiceNo",
            ],
            as_index=False,
        )
        .agg(
            invoice_revenue=("revenue", "sum"),
            invoice_quantity=("Quantity", "sum"),
            distinct_products=("StockCode", "nunique"),
            invoice_date=("InvoiceDate", "min"),
        )
    )

    behavior = (
        invoice_data.groupby(CLUSTER_COLUMN)
        .agg(
            invoice_count=("InvoiceNo", "nunique"),
            customer_count=("CustomerID", "nunique"),
            mean_invoice_value=("invoice_revenue", "mean"),
            median_invoice_value=("invoice_revenue", "median"),
            mean_products_per_invoice=("distinct_products", "mean"),
            median_products_per_invoice=("distinct_products", "median"),
            mean_quantity_per_invoice=("invoice_quantity", "mean"),
            median_quantity_per_invoice=("invoice_quantity", "median"),
        )
        .reset_index()
        .rename(
            columns={CLUSTER_COLUMN: "cluster"}
        )
    )

    return invoice_data, behavior


# ============================================================
# VALIDATION
# ============================================================

def validate_results(
    sales,
    customer_revenue,
    cluster_summary,
    product_summary,
    invoice_data,
    assignments,
):
    print("\n[6] VALIDATING RESULTS")

    assigned_customers = set(
        assignments["CustomerID"]
    )

    analyzed_customers = set(
        customer_revenue["CustomerID"]
    )

    sales_customer_ids = set(
        sales["CustomerID"]
    )

    checks = {
        "sales_revenue_matches_customer_revenue": np.isclose(
            sales["revenue"].sum(),
            customer_revenue["revenue"].sum(),
        ),

        "sales_revenue_matches_cluster_revenue": np.isclose(
            sales["revenue"].sum(),
            cluster_summary["total_revenue"].sum(),
        ),

        "all_assigned_customers_represented": (
            analyzed_customers == assigned_customers
        ),

        "all_sales_customers_have_assignments": (
            sales_customer_ids.issubset(assigned_customers)
        ),

        "product_revenue_matches_sales": np.isclose(
            product_summary["revenue"].sum(),
            sales["revenue"].sum(),
        ),

        "invoice_revenue_matches_sales": np.isclose(
            invoice_data["invoice_revenue"].sum(),
            sales["revenue"].sum(),
        ),

        "cluster_customer_counts_match": (
            cluster_summary["customer_count"].sum()
            == customer_revenue["CustomerID"].nunique()
        ),
    }

    for name, passed in checks.items():
        print(
            f"{name}: "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    print(
        f"Assigned customers: "
        f"{len(assigned_customers):,}"
    )

    print(
        f"Analyzed customers: "
        f"{len(analyzed_customers):,}"
    )

    print(
        f"Sales customers: "
        f"{len(sales_customer_ids):,}"
    )

    if not all(checks.values()):
        raise ValueError(
            "One or more validation checks failed."
        )


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    transactions, assignments = load_data()

    sales = prepare_sales(
        transactions,
        assignments,
    )

    (
        customer_revenue,
        cluster_summary,
    ) = analyze_revenue(sales)

    (
        product_summary,
        top_products,
    ) = analyze_products(sales)

    (
        invoice_data,
        behavior,
    ) = analyze_transaction_behavior(sales)

    validate_results(
        sales,
        customer_revenue,
        cluster_summary,
        product_summary,
        invoice_data,
        assignments,
    )

    print("\n[7] SAVING OUTPUTS")

    outputs = {
        "customer_revenue_by_customer.csv": customer_revenue,

        "customer_segment_revenue_summary.csv": cluster_summary,

        "customer_segment_product_summary.csv": product_summary,

        "customer_segment_top_products.csv": top_products,

        "customer_segment_invoice_details.csv": invoice_data,

        "customer_segment_transaction_behavior.csv": behavior,
    }

    for filename, dataframe in outputs.items():
        path = OUTPUT_DIR / filename

        dataframe.to_csv(
            path,
            index=False,
        )

        print(f"Saved: {filename}")

    print("\n[8] CLUSTER REVENUE SUMMARY")
    print(
        cluster_summary.to_string(index=False)
    )

    print("\n[9] TRANSACTION BEHAVIOR")
    print(
        behavior.to_string(index=False)
    )

    print("\n[10] TOP PRODUCTS")
    print(
        top_products.to_string(index=False)
    )

    print("\n" + "=" * 65)
    print(
        "CUSTOMER SEGMENT BUSINESS INTELLIGENCE COMPLETED"
    )
    print("=" * 65)


if __name__ == "__main__":
    main()
