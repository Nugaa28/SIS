
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRANSACTIONS_PATH = (
    ROOT / "data/processed/processed_transactions_v3.csv"
)

ASSIGNMENTS_PATH = (
    ROOT
    / "reports/eda/customer/clustering/profiling/"
    / "customer_cluster_assignments.csv"
)

OUTPUT_DIR = (
    ROOT / "reports/eda/customer/clustering/product_affinity"
)

CLUSTER_COL = "log_robust_k4"

CATEGORIES = [
    "regular_product",
    "special_product",
]

MIN_CLUSTER_BUYERS = 20
MIN_OUTSIDE_BUYERS = 20
TOP_N = 20


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():
    print("\n[1] LOADING DATA")

    transactions = pd.read_csv(
        TRANSACTIONS_PATH,
        low_memory=False,
    )

    assignments = pd.read_csv(
        ASSIGNMENTS_PATH,
    )

    required_tx = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "UnitPrice",
        "CustomerID",
        "business_category",
        "is_cancellation",
    ]

    required_assignment = [
        "CustomerID",
        CLUSTER_COL,
    ]

    missing_tx = (
        set(required_tx) - set(transactions.columns)
    )

    missing_assignment = (
        set(required_assignment) - set(assignments.columns)
    )

    if missing_tx:
        raise ValueError(
            f"Missing transaction columns: {missing_tx}"
        )

    if missing_assignment:
        raise ValueError(
            f"Missing assignment columns: {missing_assignment}"
        )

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

    if assignments["CustomerID"].isna().any():
        raise ValueError(
            "Missing CustomerID in assignments."
        )

    if assignments["CustomerID"].duplicated().any():
        raise ValueError(
            "Duplicate CustomerID in assignments."
        )

    if assignments[CLUSTER_COL].isna().any():
        raise ValueError(
            "Missing cluster assignments."
        )

    print(f"Transaction rows: {len(transactions):,}")

    print(
        "Assigned customers: "
        f"{assignments['CustomerID'].nunique():,}"
    )

    return transactions, assignments


# ============================================================
# 2. PREPARE ELIGIBLE SALES
# ============================================================

def prepare_sales(transactions, assignments):
    print("\n[2] PREPARING ELIGIBLE SALES")

    mask = (
        transactions["business_category"].isin(CATEGORIES)
        & (transactions["Quantity"] > 0)
        & (transactions["UnitPrice"] > 0)
        & (~transactions["is_cancellation"].fillna(True))
        & transactions["CustomerID"].notna()
        & transactions["InvoiceNo"].notna()
        & transactions["StockCode"].notna()
    )

    sales = transactions.loc[mask].copy()

    sales["revenue"] = (
        sales["Quantity"] * sales["UnitPrice"]
    )

    sales = sales.merge(
        assignments[["CustomerID", CLUSTER_COL]],
        on="CustomerID",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = int(
        (sales["_merge"] != "both").sum()
    )

    if unmatched:
        raise ValueError(
            f"{unmatched:,} eligible rows have no cluster assignment."
        )

    sales = sales.drop(
        columns=["_merge"]
    )

    if sales.empty:
        raise ValueError(
            "No eligible sales found."
        )

    if not np.isfinite(sales["revenue"]).all():
        raise ValueError(
            "Invalid revenue detected."
        )

    if (sales["revenue"] <= 0).any():
        raise ValueError(
            "Non-positive revenue detected."
        )

    print(f"Eligible sales rows: {len(sales):,}")

    print(
        "Customers represented: "
        f"{sales['CustomerID'].nunique():,}"
    )

    print(f"Unmatched rows: {unmatched:,}")

    return sales


# ============================================================
# 3. BUILD CUSTOMER-PRODUCT INCIDENCE
# ============================================================

def build_customer_product_incidence(sales):
    print("\n[3] BUILDING CUSTOMER-PRODUCT INCIDENCE")

    # Each customer is counted once per product.
    incidence = (
        sales[
            [
                "CustomerID",
                CLUSTER_COL,
                "StockCode",
            ]
        ]
        .drop_duplicates(
            subset=[
                "CustomerID",
                "StockCode",
            ]
        )
        .copy()
    )

    return incidence


# ============================================================
# 4. CALCULATE PRODUCT AFFINITY
# ============================================================

def calculate_affinity(
    sales,
    incidence,
    assignments,
):
    print("\n[4] CALCULATING CLUSTER PRODUCT AFFINITY")

    total_customers = (
        assignments["CustomerID"].nunique()
    )

    cluster_sizes = (
        assignments.groupby(CLUSTER_COL)["CustomerID"]
        .nunique()
        .to_dict()
    )

    # Unique product buyers in each cluster.
    cluster_buyers = (
        incidence.groupby(
            [
                CLUSTER_COL,
                "StockCode",
            ]
        )
        .agg(
            cluster_customer_count=(
                "CustomerID",
                "nunique",
            )
        )
        .reset_index()
    )

    # Unique product buyers globally.
    global_buyers = (
        incidence.groupby("StockCode")["CustomerID"]
        .nunique()
        .rename("global_customer_count")
        .reset_index()
    )

    # Cluster-specific transaction metrics.
    cluster_product_sales = (
        sales.groupby(
            [
                CLUSTER_COL,
                "StockCode",
            ]
        )
        .agg(
            cluster_revenue=(
                "revenue",
                "sum",
            ),
            cluster_quantity=(
                "Quantity",
                "sum",
            ),
            cluster_invoice_count=(
                "InvoiceNo",
                "nunique",
            ),
            cluster_sales_lines=(
                "InvoiceNo",
                "size",
            ),
            description=(
                "Description",
                "first",
            ),
        )
        .reset_index()
    )

    # Total revenue per cluster.
    cluster_revenue_totals = (
        sales.groupby(CLUSTER_COL)["revenue"]
        .sum()
        .to_dict()
    )

    result = cluster_buyers.merge(
        global_buyers,
        on="StockCode",
        how="left",
        validate="many_to_one",
    )

    result = result.merge(
        cluster_product_sales,
        on=[
            CLUSTER_COL,
            "StockCode",
        ],
        how="left",
        validate="one_to_one",
    )

    result = result.rename(
        columns={
            CLUSTER_COL: "cluster",
        }
    )

    # --------------------------------------------------------
    # CUSTOMER POPULATION
    # --------------------------------------------------------

    result["cluster_customer_total"] = (
        result["cluster"].map(cluster_sizes)
    )

    result["total_customer_population"] = (
        total_customers
    )

    result["outside_customer_total"] = (
        total_customers
        - result["cluster_customer_total"]
    )

    result["outside_customer_count"] = (
        result["global_customer_count"]
        - result["cluster_customer_count"]
    )

    # --------------------------------------------------------
    # CUSTOMER PENETRATION
    # --------------------------------------------------------

    result["customer_penetration_pct"] = (
        result["cluster_customer_count"]
        / result["cluster_customer_total"]
        * 100
    )

    result["outside_penetration_pct"] = (
        result["outside_customer_count"]
        / result["outside_customer_total"]
        * 100
    )

    result["global_penetration_pct"] = (
        result["global_customer_count"]
        / total_customers
        * 100
    )

    # --------------------------------------------------------
    # AFFINITY LIFT
    # --------------------------------------------------------

    result["affinity_lift"] = np.nan

    valid_outside = (
        result["outside_penetration_pct"] > 0
    )

    result.loc[
        valid_outside,
        "affinity_lift",
    ] = (
        result.loc[
            valid_outside,
            "customer_penetration_pct",
        ]
        / result.loc[
            valid_outside,
            "outside_penetration_pct",
        ]
    )

    # --------------------------------------------------------
    # CLUSTER REVENUE METRICS
    # --------------------------------------------------------

    result["cluster_revenue_total"] = (
        result["cluster"].map(
            cluster_revenue_totals
        )
    )

    result["cluster_revenue_share_pct"] = (
        result["cluster_revenue"]
        / result["cluster_revenue_total"]
        * 100
    )

    result["revenue_per_cluster_buyer"] = (
        result["cluster_revenue"]
        / result["cluster_customer_count"]
    )

    # --------------------------------------------------------
    # MINIMUM SUPPORT
    # --------------------------------------------------------

    result["meets_support_threshold"] = (
        (
            result["cluster_customer_count"]
            >= MIN_CLUSTER_BUYERS
        )
        & (
            result["outside_customer_count"]
            >= MIN_OUTSIDE_BUYERS
        )
    )

    print(
        "Product-cluster combinations: "
        f"{len(result):,}"
    )

    print(
        "Combinations meeting support threshold: "
        f"{result['meets_support_threshold'].sum():,}"
    )

    return result


# ============================================================
# 5. BUILD PRODUCT RANKINGS
# ============================================================

def build_rankings(affinity):
    print("\n[5] BUILDING PRODUCT RANKINGS")

    eligible = affinity[
        affinity["meets_support_threshold"]
        & affinity["affinity_lift"].notna()
    ].copy()

    top_penetration = (
        eligible.sort_values(
            [
                "cluster",
                "customer_penetration_pct",
                "cluster_customer_count",
            ],
            ascending=[
                True,
                False,
                False,
            ],
        )
        .groupby("cluster")
        .head(TOP_N)
        .copy()
    )

    top_affinity = (
        eligible.sort_values(
            [
                "cluster",
                "affinity_lift",
                "cluster_customer_count",
            ],
            ascending=[
                True,
                False,
                False,
            ],
        )
        .groupby("cluster")
        .head(TOP_N)
        .copy()
    )

    return (
        top_penetration,
        top_affinity,
    )


# ============================================================
# 6. BUILD CLUSTER PRODUCT OVERVIEW
# ============================================================

def build_cluster_overview(
    incidence,
    assignments,
):
    print("\n[6] BUILDING CLUSTER OVERVIEW")

    overview = (
        incidence.groupby(CLUSTER_COL)
        .agg(
            distinct_products=(
                "StockCode",
                "nunique",
            ),
            customer_product_combinations=(
                "CustomerID",
                "count",
            ),
            customers_with_products=(
                "CustomerID",
                "nunique",
            ),
        )
        .reset_index()
        .rename(
            columns={
                CLUSTER_COL: "cluster",
            }
        )
    )

    cluster_sizes = (
        assignments.groupby(CLUSTER_COL)["CustomerID"]
        .nunique()
        .to_dict()
    )

    overview["cluster_customer_total"] = (
        overview["cluster"].map(cluster_sizes)
    )

    overview["products_per_customer"] = (
        overview["customer_product_combinations"]
        / overview["customers_with_products"]
    )

    return overview


# ============================================================
# 7. VALIDATE RESULTS
# ============================================================

def validate_results(
    sales,
    incidence,
    assignments,
    affinity,
    top_penetration,
    top_affinity,
):
    print("\n[7] VALIDATING RESULTS")

    assigned = set(
        assignments["CustomerID"]
    )

    sales_customers = set(
        sales["CustomerID"]
    )

    incidence_customers = set(
        incidence["CustomerID"]
    )

    # Reconcile revenue independently for every cluster.
    expected_revenue = (
        sales.groupby(CLUSTER_COL)["revenue"]
        .sum()
        .sort_index()
    )

    actual_revenue = (
        affinity.groupby("cluster")["cluster_revenue"]
        .sum()
        .sort_index()
    )

    revenue_reconciles = (
        expected_revenue.index.equals(
            actual_revenue.index
        )
        and np.allclose(
            expected_revenue.to_numpy(),
            actual_revenue.to_numpy(),
            rtol=1e-9,
            atol=1e-6,
        )
    )

    # Every validation check must return one Boolean.
    checks = {
        "all_sales_customers_have_assignments": (
            sales_customers.issubset(assigned)
        ),

        "all_assigned_customers_have_sales": (
            sales_customers == assigned
        ),

        "incidence_customers_match_sales": (
            incidence_customers == sales_customers
        ),

        "no_duplicate_customer_product_pairs": (
            not incidence.duplicated(
                [
                    "CustomerID",
                    "StockCode",
                ]
            ).any()
        ),

        "cluster_penetration_valid": (
            affinity["customer_penetration_pct"]
            .between(0, 100)
            .all()
        ),

        "outside_penetration_valid": (
            affinity["outside_penetration_pct"]
            .between(0, 100)
            .all()
        ),

        "affinity_values_finite": (
            np.isfinite(
                affinity["affinity_lift"].dropna()
            ).all()
        ),

        "cluster_revenue_positive": (
            (affinity["cluster_revenue"] > 0).all()
        ),

        "revenue_share_valid": (
            affinity["cluster_revenue_share_pct"]
            .between(0, 100)
            .all()
        ),

        "top_penetration_respects_support": (
            (
                top_penetration["cluster_customer_count"]
                >= MIN_CLUSTER_BUYERS
            ).all()
        ),

        "top_affinity_respects_support": (
            (
                top_affinity["cluster_customer_count"]
                >= MIN_CLUSTER_BUYERS
            ).all()
            and (
                top_affinity["outside_customer_count"]
                >= MIN_OUTSIDE_BUYERS
            ).all()
        ),

        "product_revenue_reconciles": (
            bool(revenue_reconciles)
        ),
    }

    for name, passed in checks.items():
        print(
            f"{name}: "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    print(
        f"Assigned customers: {len(assigned):,}"
    )

    print(
        f"Sales customers: {len(sales_customers):,}"
    )

    print(
        f"Incidence customers: {len(incidence_customers):,}"
    )

    if not all(checks.values()):
        raise ValueError(
            "One or more validation checks failed."
        )


# ============================================================
# 8. SAVE OUTPUTS
# ============================================================

def save_outputs(
    affinity,
    top_penetration,
    top_affinity,
    overview,
):
    print("\n[8] SAVING OUTPUTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "customer_product_affinity_all.csv": affinity,

        "customer_product_top_penetration.csv": (
            top_penetration
        ),

        "customer_product_top_affinity.csv": (
            top_affinity
        ),

        "customer_segment_product_overview.csv": (
            overview
        ),
    }

    for filename, dataframe in outputs.items():
        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

        print(f"Saved: {filename}")


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

def display_results(
    top_penetration,
    top_affinity,
    overview,
):
    display_columns = [
        "cluster",
        "StockCode",
        "description",
        "cluster_customer_count",
        "customer_penetration_pct",
        "outside_customer_count",
        "outside_penetration_pct",
        "affinity_lift",
        "cluster_revenue",
        "cluster_revenue_share_pct",
    ]

    print("\n[9] TOP PRODUCT PENETRATION")

    print(
        top_penetration[
            display_columns
        ].to_string(index=False)
    )

    print("\n[10] TOP PRODUCT AFFINITY")

    print(
        top_affinity[
            display_columns
        ].to_string(index=False)
    )

    print("\n[11] CLUSTER PRODUCT OVERVIEW")

    print(
        overview.to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():
    transactions, assignments = load_data()

    sales = prepare_sales(
        transactions,
        assignments,
    )

    incidence = build_customer_product_incidence(
        sales,
    )

    affinity = calculate_affinity(
        sales,
        incidence,
        assignments,
    )

    top_penetration, top_affinity = build_rankings(
        affinity,
    )

    overview = build_cluster_overview(
        incidence,
        assignments,
    )

    validate_results(
        sales,
        incidence,
        assignments,
        affinity,
        top_penetration,
        top_affinity,
    )

    save_outputs(
        affinity,
        top_penetration,
        top_affinity,
        overview,
    )

    display_results(
        top_penetration,
        top_affinity,
        overview,
    )

    print("\n" + "=" * 65)
    print("CUSTOMER PRODUCT AFFINITY ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
