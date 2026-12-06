
from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions_v3.csv"
)

TABLE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "eda"
    / "customer"
    / "tables"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "eda"
    / "customer"
    / "figures"
)

SNAPSHOT_DATE = "2010-12-10"


# ============================================================
# IMPORT CUSTOMER ANALYSIS MODULE
# ============================================================

from src.customer_analysis import (
    prepare_customer_data,
    build_customer_metrics,
    analyze_customer_distribution,
    analyze_customer_concentration,
    build_rfm_segments,
)


# ============================================================
# UTILITIES
# ============================================================

def create_output_directories():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, filename: str):
    output_path = TABLE_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path.relative_to(PROJECT_ROOT)}")


def save_figure(fig, filename: str):
    output_path = FIGURE_DIR / filename
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path.relative_to(PROJECT_ROOT)}")


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():
    print("\n[1] LOADING DATA")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Loaded rows: {len(df):,}")
    print(f"Loaded columns: {len(df.columns):,}")

    return df


# ============================================================
# 2. PREPARE CUSTOMER TRANSACTIONS
# ============================================================

def prepare_data(df):
    print("\n[2] PREPARING CUSTOMER TRANSACTIONS")

    sales = prepare_customer_data(df)

    print(f"Eligible customer transactions: {len(sales):,}")
    print(
        "Unique customers:",
        f"{sales['CustomerID'].nunique():,}"
    )

    save_table(
        sales,
        "eligible_customer_transactions.csv"
    )

    return sales


# ============================================================
# 3. BUILD CUSTOMER METRICS
# ============================================================

def build_metrics(sales):
    print("\n[3] BUILDING CUSTOMER METRICS")

    metrics = build_customer_metrics(
        sales,
        snapshot_date=SNAPSHOT_DATE,
    )

    print(f"Customer count: {len(metrics):,}")
    print(
        "Total customer revenue:",
        f"{metrics['monetary'].sum():,.2f}"
    )

    save_table(
        metrics,
        "customer_rfm_metrics.csv"
    )

    return metrics


# ============================================================
# 4. CUSTOMER DISTRIBUTION ANALYSIS
# ============================================================

def run_distribution_analysis(metrics):
    print("\n[4] CUSTOMER DISTRIBUTION ANALYSIS")

    # FIX:
    # analyze_customer_distribution() mengembalikan dictionary.
    # Karena itu, hasil harus diakses menggunakan key.
    distribution_results = analyze_customer_distribution(metrics)

    summary = distribution_results["summary"]

    frequency_distribution = (
        distribution_results["frequency_distribution"]
    )

    save_table(
        summary,
        "customer_distribution_summary.csv"
    )

    save_table(
        frequency_distribution,
        "customer_frequency_distribution.csv"
    )

    print("\nCustomer distribution summary:")
    print(summary.to_string(index=False))

    return summary, frequency_distribution


# ============================================================
# 5. CUSTOMER REVENUE CONCENTRATION
# ============================================================

def run_concentration_analysis(metrics):
    print("\n[5] CUSTOMER REVENUE CONCENTRATION")

    concentration_results = analyze_customer_concentration(
        metrics
    )

    ranking = concentration_results["ranking"]

    concentration = concentration_results["concentration"]

    save_table(
        ranking,
        "customer_revenue_ranking.csv"
    )

    save_table(
        concentration,
        "customer_revenue_concentration.csv"
    )

    print("\nRevenue concentration:")
    print(concentration.to_string(index=False))

    return ranking, concentration


# ============================================================
# 6. RFM SCORING
# ============================================================

def run_rfm_analysis(metrics):
    print("\n[6] RFM SCORING")

    rfm = build_rfm_segments(metrics)

    save_table(
        rfm,
        "customer_rfm_scored.csv"
    )

    score_summary = (
        rfm.groupby(
            ["R_score", "F_score", "M_score"],
            dropna=False,
        )
        .size()
        .reset_index(name="customer_count")
    )

    save_table(
        score_summary,
        "rfm_score_summary.csv"
    )

    print("\nRFM score distribution:")
    print(score_summary.to_string(index=False))

    print("\nRFM total score statistics:")
    print(
        rfm["RFM_total_score"]
        .describe()
        .to_string()
    )

    return rfm, score_summary


# ============================================================
# 7. VISUALIZATION
# ============================================================

def create_visualizations(
    metrics,
    ranking,
    rfm,
):
    print("\n[7] GENERATING VISUALIZATIONS")

    # --------------------------------------------------------
    # Recency Distribution
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        metrics["recency"],
        bins=30,
        edgecolor="black",
    )

    ax.set_title("Customer Recency Distribution")
    ax.set_xlabel("Recency (Days)")
    ax.set_ylabel("Number of Customers")
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "customer_recency_distribution.png")

    # --------------------------------------------------------
    # Frequency Distribution
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        metrics["frequency"],
        bins=30,
        edgecolor="black",
    )

    ax.set_title("Customer Frequency Distribution")
    ax.set_xlabel("Number of Unique Invoices")
    ax.set_ylabel("Number of Customers")
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "customer_frequency_distribution.png")

    # --------------------------------------------------------
    # Monetary Distribution
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        metrics["monetary"],
        bins=40,
        edgecolor="black",
    )

    ax.set_title("Customer Monetary Distribution")
    ax.set_xlabel("Total Revenue")
    ax.set_ylabel("Number of Customers")
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "customer_monetary_distribution.png")

    # --------------------------------------------------------
    # Customer Revenue Pareto
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    customer_rank = ranking["customer_rank"]

    cumulative_share = (
        ranking["cumulative_revenue_share"] * 100
    )

    ax.plot(
        customer_rank,
        cumulative_share,
    )

    ax.axhline(
        80,
        linestyle="--",
        label="80% Revenue",
    )

    ax.set_title("Customer Revenue Concentration")
    ax.set_xlabel("Customer Rank")
    ax.set_ylabel("Cumulative Revenue Share (%)")
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(fig, "customer_revenue_concentration.png")

    # --------------------------------------------------------
    # RFM Total Score Distribution
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    rfm["RFM_total_score"].value_counts().sort_index().plot(
        kind="bar",
        ax=ax,
        edgecolor="black",
    )

    ax.set_title("RFM Total Score Distribution")
    ax.set_xlabel("RFM Total Score")
    ax.set_ylabel("Number of Customers")
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "customer_rfm_score_distribution.png")


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    print("=" * 65)
    print("          SIS EDA-04: CUSTOMER ANALYSIS")
    print("=" * 65)

    create_output_directories()

    # 1. Load
    df = load_data()

    # 2. Prepare
    sales = prepare_data(df)

    # 3. Build metrics
    metrics = build_metrics(sales)

    # 4. Distribution
    run_distribution_analysis(metrics)

    # 5. Revenue concentration
    ranking, concentration = run_concentration_analysis(
        metrics
    )

    # 6. RFM
    rfm, score_summary = run_rfm_analysis(metrics)

    # 7. Visualizations
    create_visualizations(
        metrics=metrics,
        ranking=ranking,
        rfm=rfm,
    )

    print("\n" + "=" * 65)
    print("EDA-04 CUSTOMER ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"Customer count: {len(metrics):,}")
    print(f"Eligible transaction rows: {len(sales):,}")

    print(
        "Customer revenue:",
        f"{metrics['monetary'].sum():,.2f}"
    )

    print(
        "Average customer monetary:",
        f"{metrics['monetary'].mean():,.2f}"
    )

    print(
        "Median customer frequency:",
        f"{metrics['frequency'].median():.0f}"
    )

    print("\nOutput directories:")
    print(f"Tables : {TABLE_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
