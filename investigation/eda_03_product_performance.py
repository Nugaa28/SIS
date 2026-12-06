
from pathlib import Path
import sys
import json

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.product_analysis import analyze_products


DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "processed_transactions_v3.csv"
)

OUTPUT_DIR = BASE_DIR / "reports" / "eda" / "product"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

for directory in [TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


TOP_N = 20

PRODUCT_CATEGORIES = [
    "regular_product",
    "special_product"
]


# ==========================================================
# 2. LOAD AND VALIDATE DATA
# ==========================================================

def load_data():

    print("\n[1] LOADING DATA")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False
    )

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "UnitPrice",
        "business_category"
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print(f"Loaded rows: {len(df):,}")
    print(f"Loaded columns: {len(df.columns):,}")

    return df


# ==========================================================
# 3. PREPARE ELIGIBLE PRODUCT SALES
# ==========================================================

def prepare_product_sales(df):

    print("\n[2] PREPARING PRODUCT SALES")

    data = df.copy()

    data["Quantity"] = pd.to_numeric(
        data["Quantity"],
        errors="coerce"
    )

    data["UnitPrice"] = pd.to_numeric(
        data["UnitPrice"],
        errors="coerce"
    )

    # Normalize business category
    data["business_category"] = (
        data["business_category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Normalize cancellation flag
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

    # Eligible product sales definition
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

    if "InvoiceDate" in sales.columns:

        sales["InvoiceDate"] = pd.to_datetime(
            sales["InvoiceDate"],
            errors="coerce"
        )

    print(
        f"Eligible product sales rows: "
        f"{len(sales):,}"
    )

    print(
        f"Unique products: "
        f"{sales['StockCode'].nunique():,}"
    )

    print(
        f"Product gross revenue: "
        f"{sales['revenue'].sum():,.2f}"
    )

    return sales


# ==========================================================
# 4. CALL REUSABLE PRODUCT ANALYSIS MODULE
# ==========================================================

def run_product_module(df):

    print("\n[3] RUNNING PRODUCT ANALYSIS MODULE")

    results = analyze_products(
        df,
        product_col="StockCode",
        description_col="Description",
        quantity_col="Quantity",
        price_col="UnitPrice",
        category_col="business_category",
        top_n=TOP_N
    )

    print(
        "\nReusable product module completed."
    )

    return results


# ==========================================================
# 5. BUILD PRODUCT PERFORMANCE TABLE
# ==========================================================

def build_product_performance(sales):

    print(
        "\n[4] BUILDING PRODUCT PERFORMANCE TABLE"
    )

    aggregations = {
        "total_quantity": (
            "Quantity",
            "sum"
        ),

        "total_revenue": (
            "revenue",
            "sum"
        ),

        "sales_lines": (
            "InvoiceNo",
            "size"
        ),

        "invoice_count": (
            "InvoiceNo",
            "nunique"
        ),

        "average_unit_price": (
            "UnitPrice",
            "mean"
        ),

        "weighted_unit_price": (
            "revenue",
            "sum"
        )
    }

    if "CustomerID" in sales.columns:

        aggregations["customer_count"] = (
            "CustomerID",
            "nunique"
        )

    if "InvoiceDate" in sales.columns:

        aggregations["active_sales_days"] = (
            "InvoiceDate",
            lambda x: x.dt.normalize().nunique()
        )

    performance = (
        sales.groupby("StockCode")
        .agg(**aggregations)
        .reset_index()
    )

    # Weighted average selling price
    performance["weighted_unit_price"] = (
        performance["weighted_unit_price"]
        / performance["total_quantity"]
    )

    # Most common product description
    descriptions = (
        sales.groupby("StockCode")["Description"]
        .agg(
            lambda values: (
                values.dropna().mode().iloc[0]
                if not values.dropna().mode().empty
                else None
            )
        )
        .rename("product_description")
        .reset_index()
    )

    performance = performance.merge(
        descriptions,
        on="StockCode",
        how="left"
    )

    total_revenue = (
        performance["total_revenue"].sum()
    )

    total_quantity = (
        performance["total_quantity"].sum()
    )

    performance["revenue_share_pct"] = (
        performance["total_revenue"]
        / total_revenue
        * 100
    )

    performance["quantity_share_pct"] = (
        performance["total_quantity"]
        / total_quantity
        * 100
    )

    # Sort products by revenue
    performance = (
        performance.sort_values(
            "total_revenue",
            ascending=False
        )
        .reset_index(drop=True)
    )

    performance["revenue_rank"] = (
        performance.index + 1
    )

    # Cumulative revenue contribution
    performance[
        "cumulative_revenue_share_pct"
    ] = (
        performance["revenue_share_pct"].cumsum()
    )

    performance.to_csv(
        TABLE_DIR / "product_performance.csv",
        index=False
    )

    print(
        f"Products analyzed: {len(performance):,}"
    )

    return performance


# ==========================================================
# 6. TOP PRODUCT ANALYSIS
# ==========================================================

def export_top_products(performance):

    print("\n[5] EXPORTING TOP PRODUCTS")

    top_revenue = (
        performance.head(TOP_N).copy()
    )

    top_quantity = (
        performance.sort_values(
            "total_quantity",
            ascending=False
        )
        .head(TOP_N)
        .copy()
    )

    top_revenue.to_csv(
        TABLE_DIR / "top_products_by_revenue.csv",
        index=False
    )

    top_quantity.to_csv(
        TABLE_DIR / "top_products_by_quantity.csv",
        index=False
    )

    print("\nTOP PRODUCTS BY REVENUE")

    print(
        top_revenue[
            [
                "StockCode",
                "product_description",
                "total_revenue",
                "revenue_share_pct"
            ]
        ].to_string(index=False)
    )

    print("\nTOP PRODUCTS BY QUANTITY")

    print(
        top_quantity[
            [
                "StockCode",
                "product_description",
                "total_quantity",
                "quantity_share_pct"
            ]
        ].to_string(index=False)
    )


# ==========================================================
# 7. REVENUE CONCENTRATION / PARETO ANALYSIS
# ==========================================================

def analyze_concentration(performance):

    print("\n[6] REVENUE CONCENTRATION")

    total_products = len(performance)

    if total_products == 0:
        raise ValueError(
            "No eligible products available for concentration analysis."
        )

    thresholds = [1, 5, 10, 20, 50, 80]

    rows = []

    for threshold in thresholds:

        # Find the first product that reaches
        # or exceeds the target threshold.
        crossing = (
            performance[
                "cumulative_revenue_share_pct"
            ] >= threshold
        )

        if crossing.any():

            product_count = (
                crossing.idxmax() + 1
            )

        else:

            product_count = total_products

        selected = performance.iloc[
            :product_count
        ]

        rows.append({

            "target_revenue_threshold_pct": (
                threshold
            ),

            "product_count": (
                product_count
            ),

            "product_share_pct": (
                product_count
                / total_products
                * 100
            ),

            "actual_revenue_share_pct": (
                selected[
                    "revenue_share_pct"
                ].sum()
            )
        })

    concentration = pd.DataFrame(rows)

    concentration.to_csv(
        TABLE_DIR / "product_concentration.csv",
        index=False
    )

    print(
        concentration.to_string(index=False)
    )

    return concentration


# ==========================================================
# 8. REVENUE VS SALES VOLUME
# ==========================================================

def analyze_revenue_volume_relationship(
    performance
):

    print(
        "\n[7] REVENUE VS SALES VOLUME"
    )

    correlation = (
        performance[
            [
                "total_quantity",
                "total_revenue"
            ]
        ]
        .corr(method="spearman")
        .iloc[0, 1]
    )

    summary = {

        "spearman_correlation_quantity_revenue": (
            float(correlation)
        ),

        "product_count": (
            int(len(performance))
        ),

        "median_quantity": (
            float(
                performance[
                    "total_quantity"
                ].median()
            )
        ),

        "median_revenue": (
            float(
                performance[
                    "total_revenue"
                ].median()
            )
        )
    }

    print(
        "Spearman correlation "
        "(quantity vs revenue): "
        f"{correlation:.4f}"
    )

    # Median-based descriptive segmentation
    median_quantity = (
        performance["total_quantity"].median()
    )

    median_revenue = (
        performance["total_revenue"].median()
    )

    def classify_product(row):

        high_volume = (
            row["total_quantity"]
            >= median_quantity
        )

        high_revenue = (
            row["total_revenue"]
            >= median_revenue
        )

        if high_volume and high_revenue:
            return "high_volume_high_revenue"

        if high_volume and not high_revenue:
            return "high_volume_low_revenue"

        if not high_volume and high_revenue:
            return "low_volume_high_revenue"

        return "low_volume_low_revenue"

    segmented = performance.copy()

    segmented["performance_segment"] = (
        segmented.apply(
            classify_product,
            axis=1
        )
    )

    segment_summary = (
        segmented.groupby(
            "performance_segment"
        )
        .agg(
            product_count=(
                "StockCode",
                "count"
            ),

            total_revenue=(
                "total_revenue",
                "sum"
            ),

            total_quantity=(
                "total_quantity",
                "sum"
            )
        )
        .reset_index()
    )

    segmented.to_csv(
        TABLE_DIR / "product_performance_segments.csv",
        index=False
    )

    segment_summary.to_csv(
        TABLE_DIR / "product_segment_summary.csv",
        index=False
    )

    with open(
        TABLE_DIR / "product_relationship_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nPRODUCT SEGMENT SUMMARY")

    print(
        segment_summary.to_string(index=False)
    )

    return (
        summary,
        segmented,
        segment_summary
    )


# ==========================================================
# 9. FORECASTING CANDIDATE INFORMATION
# ==========================================================

def export_forecasting_candidates(
    sales,
    performance
):

    print(
        "\n[8] EXPORTING FORECASTING CANDIDATE INFORMATION"
    )

    columns = [
        "StockCode",
        "product_description",
        "total_quantity",
        "total_revenue",
        "sales_lines",
        "invoice_count"
    ]

    if "active_sales_days" in performance.columns:

        columns.append(
            "active_sales_days"
        )

    candidates = performance[
        columns
    ].copy()

    candidates.to_csv(
        TABLE_DIR / "product_forecasting_candidates.csv",
        index=False
    )

    print(
        "Exported product-level activity metrics."
    )

    print(
        "No forecasting eligibility threshold "
        "has been imposed at this stage."
    )


# ==========================================================
# 10. VISUALIZATION
# ==========================================================

def create_visualizations(
    performance,
    concentration,
    segmented,
    segment_summary
):

    print(
        "\n[9] CREATING VISUALIZATIONS"
    )

    # ------------------------------------------------------
    # A. TOP PRODUCTS BY REVENUE
    # ------------------------------------------------------

    top = (
        performance.head(15)
        .sort_values("total_revenue")
    )

    plt.figure(figsize=(12, 7))

    plt.barh(
        top["StockCode"].astype(str),
        top["total_revenue"]
    )

    plt.title(
        "Top 15 Products by Gross Revenue"
    )

    plt.xlabel("Gross Revenue")
    plt.ylabel("StockCode")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "top_products_by_revenue.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # B. TOP PRODUCTS BY QUANTITY
    # ------------------------------------------------------

    top = (
        performance.sort_values(
            "total_quantity",
            ascending=False
        )
        .head(15)
        .sort_values("total_quantity")
    )

    plt.figure(figsize=(12, 7))

    plt.barh(
        top["StockCode"].astype(str),
        top["total_quantity"]
    )

    plt.title(
        "Top 15 Products by Sales Quantity"
    )

    plt.xlabel("Total Quantity")
    plt.ylabel("StockCode")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "top_products_by_quantity.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # C. PARETO CURVE
    # ------------------------------------------------------

    total_products = len(performance)

    product_percentage = (
        performance.index + 1
    ) / total_products * 100

    # Determine product count needed
    # to reach 80% revenue contribution.
    crossing_80 = (
        performance[
            "cumulative_revenue_share_pct"
        ] >= 80
    )

    if crossing_80.any():

        products_for_80 = (
            crossing_80.idxmax() + 1
        )

    else:

        products_for_80 = total_products

    product_share_for_80 = (
        products_for_80
        / total_products
        * 100
    )

    plt.figure(figsize=(12, 7))

    plt.plot(
        product_percentage,
        performance[
            "cumulative_revenue_share_pct"
        ],
        label="Cumulative revenue"
    )

    plt.axhline(
        y=80,
        linestyle="--",
        label="80% revenue reference"
    )

    plt.axvline(
        x=product_share_for_80,
        linestyle=":",
        label=(
            f"80% reached at "
            f"{product_share_for_80:.2f}% of products"
        )
    )

    plt.title(
        "Product Revenue Concentration (Pareto)"
    )

    plt.xlabel(
        "Cumulative Share of Products (%)"
    )

    plt.ylabel(
        "Cumulative Revenue Share (%)"
    )

    plt.xlim(0, 100)
    plt.ylim(0, 105)

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "product_revenue_pareto.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # D. REVENUE VS QUANTITY (LOG-LOG SCALE)
    # ------------------------------------------------------

    plt.figure(figsize=(10, 7))

    plt.scatter(
        performance["total_quantity"],
        performance["total_revenue"],
        alpha=0.45
    )

    # Log scale improves visibility
    # for highly skewed product distributions.
    plt.xscale("log")
    plt.yscale("log")

    plt.title(
        "Product Revenue vs Sales Quantity (Log Scale)"
    )

    plt.xlabel(
        "Total Quantity (log scale)"
    )

    plt.ylabel(
        "Total Revenue (log scale)"
    )

    plt.grid(
        True,
        which="both",
        linestyle="--",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "product_revenue_vs_quantity.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # E. PRODUCT SEGMENT DISTRIBUTION
    # ------------------------------------------------------

    plt.figure(figsize=(11, 6))

    plt.bar(
        segment_summary[
            "performance_segment"
        ],
        segment_summary[
            "product_count"
        ]
    )

    plt.title(
        "Product Performance Segment Distribution"
    )

    plt.xlabel(
        "Performance Segment"
    )

    plt.ylabel(
        "Number of Products"
    )

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "product_segment_distribution.png",
        dpi=300
    )

    plt.close()

    print(
        "Visualizations saved."
    )


# ==========================================================
# 11. MAIN EXECUTION
# ==========================================================

def main():

    print("\n" + "=" * 65)

    print(
        "          SIS EDA-03: PRODUCT PERFORMANCE ANALYSIS"
    )

    print("=" * 65)

    raw_data = load_data()

    # Run reusable product analysis module
    run_product_module(raw_data)

    # Prepare consistent eligible sales dataset
    sales = prepare_product_sales(raw_data)

    # Build product-level performance metrics
    performance = build_product_performance(
        sales
    )

    # Export product rankings
    export_top_products(
        performance
    )

    # Analyze revenue concentration
    concentration = analyze_concentration(
        performance
    )

    # Analyze volume-revenue relationship
    (
        relationship,
        segmented,
        segment_summary
    ) = analyze_revenue_volume_relationship(
        performance
    )

    # Export forecasting candidate information
    export_forecasting_candidates(
        sales,
        performance
    )

    # Generate visualizations
    create_visualizations(
        performance,
        concentration,
        segmented,
        segment_summary
    )

    print("\n" + "=" * 65)
    print("EDA-03 COMPLETED")
    print("=" * 65)

    print(
        f"\nOutput directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
