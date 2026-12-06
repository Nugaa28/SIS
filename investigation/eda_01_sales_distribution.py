from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Menggunakan hasil preprocessing pipeline V3 yang sudah
# lolos export validation dan round-trip validation.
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
)

TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

for directory in [TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD DATA
# =====================================================

def load_data():

    print("\n[1] LOADING DATA")
    print(f"Dataset path: {DATA_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")

    return df


# =====================================================
# 3. PREPARE ANALYSIS DATA
# =====================================================

def prepare_data(df):

    print("\n[2] PREPARING DATA")

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "Quantity",
        "UnitPrice",
        "gross_revenue",
        "net_revenue",
        "business_category",
        "is_cancellation"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    data = df.copy()

    numeric_columns = [
        "Quantity",
        "UnitPrice",
        "gross_revenue",
        "net_revenue"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    product_categories = [
        "regular_product",
        "special_product"
    ]

    sales_mask = (
        data["business_category"].isin(
            product_categories
        )
        & (data["Quantity"] > 0)
        & (data["UnitPrice"] > 0)
        & (~data["is_cancellation"])
    )

    sales_data = data[sales_mask].copy()

    print(f"Total records: {len(data):,}")
    print(
        f"Eligible product sales lines: "
        f"{len(sales_data):,}"
    )

    return data, sales_data


# =====================================================
# 4. REVENUE DISTRIBUTION
# =====================================================

def analyze_revenue(sales_data):

    print("\n[3] REVENUE DISTRIBUTION")

    revenue = (
        sales_data["gross_revenue"]
        .dropna()
    )

    if revenue.empty:
        raise ValueError(
            "No valid revenue data available."
        )

    summary = revenue.describe()

    summary["skewness"] = revenue.skew()
    summary["kurtosis"] = revenue.kurtosis()

    print(summary)

    result = (
        summary
        .rename_axis("metric")
        .reset_index(name="value")
    )

    result.to_csv(
        TABLE_DIR / "revenue_distribution.csv",
        index=False
    )

    return revenue


# =====================================================
# 5. QUANTITY DISTRIBUTION
# =====================================================

def analyze_quantity(sales_data):

    print("\n[4] QUANTITY DISTRIBUTION")

    quantity = (
        sales_data["Quantity"]
        .dropna()
    )

    if quantity.empty:
        raise ValueError(
            "No valid quantity data available."
        )

    summary = quantity.describe()

    summary["skewness"] = quantity.skew()
    summary["kurtosis"] = quantity.kurtosis()

    print(summary)

    result = (
        summary
        .rename_axis("metric")
        .reset_index(name="value")
    )

    result.to_csv(
        TABLE_DIR / "quantity_distribution.csv",
        index=False
    )

    return quantity


# =====================================================
# 6. TRANSACTION STATISTICS
# =====================================================

def analyze_transactions(data, sales_data):

    print("\n[5] TRANSACTION STATISTICS")

    results = {
        "total_transaction_lines": len(data),

        "eligible_product_sales_lines": len(sales_data),

        "unique_invoices": (
            data["InvoiceNo"].nunique()
        ),

        "unique_products": (
            sales_data["StockCode"].nunique()
        ),

        "unique_customers": (
            data["CustomerID"].nunique()
            if "CustomerID" in data.columns
            else None
        ),

        "total_gross_product_revenue": (
            sales_data["gross_revenue"].sum()
        ),

        "total_product_quantity": (
            sales_data["Quantity"].sum()
        )
    }

    for key, value in results.items():
        print(f"{key}: {value}")

    pd.DataFrame(
        results.items(),
        columns=["metric", "value"]
    ).to_csv(
        TABLE_DIR / "transaction_statistics.csv",
        index=False
    )

    return results


# =====================================================
# 7. OUTLIER INVESTIGATION
# =====================================================

def analyze_outliers(series, metric_name):

    print(
        f"\n[6] OUTLIER ANALYSIS: {metric_name}"
    )

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = series[
        (series < lower_bound)
        | (series > upper_bound)
    ]

    outlier_percentage = (
        len(outliers) / len(series) * 100
        if len(series) > 0
        else 0
    )

    print(f"Q1: {q1:,.2f}")
    print(f"Q3: {q3:,.2f}")
    print(f"IQR: {iqr:,.2f}")
    print(f"Lower bound: {lower_bound:,.2f}")
    print(f"Upper bound: {upper_bound:,.2f}")
    print(f"Outliers: {len(outliers):,}")
    print(
        f"Outlier percentage: "
        f"{outlier_percentage:.2f}%"
    )

    return {
        "metric": metric_name,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": len(outliers),
        "outlier_percentage": outlier_percentage
    }


# =====================================================
# 8. VISUALIZATION
# =====================================================

def create_visualizations(revenue, quantity):

    print("\n[7] CREATING VISUALIZATIONS")

    # Revenue histogram
    plt.figure(figsize=(10, 6))

    plt.hist(
        revenue,
        bins=50,
        edgecolor="black"
    )

    plt.title("Product Revenue Distribution")
    plt.xlabel("Revenue")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "revenue_distribution.png",
        dpi=300
    )

    plt.close()

    # Quantity histogram
    plt.figure(figsize=(10, 6))

    plt.hist(
        quantity,
        bins=50,
        edgecolor="black"
    )

    plt.title("Product Quantity Distribution")
    plt.xlabel("Quantity")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "quantity_distribution.png",
        dpi=300
    )

    plt.close()

    # Revenue boxplot
    plt.figure(figsize=(10, 5))

    plt.boxplot(
        revenue,
        orientation="horizontal"
    )

    plt.title("Product Revenue Boxplot")
    plt.xlabel("Revenue")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "revenue_boxplot.png",
        dpi=300
    )

    plt.close()

    # Quantity boxplot
    plt.figure(figsize=(10, 5))

    plt.boxplot(
        quantity,
        orientation="horizontal"
    )

    plt.title("Product Quantity Boxplot")
    plt.xlabel("Quantity")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "quantity_boxplot.png",
        dpi=300
    )

    plt.close()

    print("Visualizations saved.")


# =====================================================
# 9. MAIN EXECUTION
# =====================================================

def main():

    print("=" * 60)
    print("       SIS EDA-01: SALES DISTRIBUTION")
    print("=" * 60)

    df = load_data()

    data, sales_data = prepare_data(df)

    revenue = analyze_revenue(
        sales_data
    )

    quantity = analyze_quantity(
        sales_data
    )

    transaction_results = analyze_transactions(
        data,
        sales_data
    )

    revenue_outliers = analyze_outliers(
        revenue,
        "gross_revenue"
    )

    quantity_outliers = analyze_outliers(
        quantity,
        "quantity"
    )

    outlier_results = pd.DataFrame([
        revenue_outliers,
        quantity_outliers
    ])

    outlier_results.to_csv(
        TABLE_DIR / "outlier_analysis.csv",
        index=False
    )

    create_visualizations(
        revenue,
        quantity
    )

    print("\n" + "=" * 60)
    print("EDA-01 COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
