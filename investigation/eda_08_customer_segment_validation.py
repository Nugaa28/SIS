
from pathlib import Path
from itertools import combinations
import sys

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

METRICS_PATH = (
    ROOT_DIR
    / "reports/eda/customer/tables/customer_rfm_metrics.csv"
)

ASSIGNMENTS_PATH = (
    ROOT_DIR
    / "reports/eda/customer/clustering/profiling/"
    / "customer_cluster_assignments.csv"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "reports/eda/customer/clustering/validation"
)

PRIMARY_CONFIG = "log_robust"
K_VALUES = [2, 3, 4]

FEATURES = ["recency", "frequency", "monetary"]

DESCRIPTIVE_FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "average_order_value",
    "total_quantity",
    "sales_lines",
    "active_sales_days",
    "customer_lifetime_days",
]


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_data():
    print("\n[1] LOADING DATA")

    metrics = pd.read_csv(METRICS_PATH)
    assignments = pd.read_csv(ASSIGNMENTS_PATH)

    required_metrics = [
        "CustomerID",
        *DESCRIPTIVE_FEATURES,
    ]

    required_assignments = [
        "CustomerID",
        *[
            f"{config}_k{k}"
            for config in ["log_standard", "log_robust"]
            for k in K_VALUES
        ],
    ]

    missing_metrics = set(required_metrics) - set(metrics.columns)
    missing_assignments = set(required_assignments) - set(
        assignments.columns
    )

    if missing_metrics:
        raise ValueError(
            f"Missing metrics columns: {missing_metrics}"
        )

    if missing_assignments:
        raise ValueError(
            f"Missing assignment columns: {missing_assignments}"
        )

    # Normalize customer IDs before merging.
    metrics["CustomerID"] = pd.to_numeric(
        metrics["CustomerID"], errors="coerce"
    )

    assignments["CustomerID"] = pd.to_numeric(
        assignments["CustomerID"], errors="coerce"
    )

    if metrics["CustomerID"].isna().any():
        raise ValueError("Invalid CustomerID in metrics.")

    if assignments["CustomerID"].isna().any():
        raise ValueError("Invalid CustomerID in assignments.")

    if metrics["CustomerID"].duplicated().any():
        raise ValueError("Duplicate CustomerID in metrics.")

    if assignments["CustomerID"].duplicated().any():
        raise ValueError("Duplicate CustomerID in assignments.")

    data = metrics.merge(
        assignments,
        on="CustomerID",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(metrics) or len(data) != len(assignments):
        raise ValueError(
            "Customer populations do not match between files."
        )

    for column in DESCRIPTIVE_FEATURES:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    if data[DESCRIPTIVE_FEATURES].isna().any().any():
        raise ValueError("Missing or invalid customer metrics.")

    for column in FEATURES:
        if not np.isfinite(data[column]).all():
            raise ValueError(f"Non-finite values in {column}.")

    if (data[FEATURES] < 0).any().any():
        raise ValueError("Negative values detected in RFM features.")

    print(f"Customers loaded: {len(data):,}")
    print("Data validation: PASSED")

    return data


# ============================================================
# HOLM MULTIPLE TESTING CORRECTION
# ============================================================

def holm_adjust(p_values):
    """
    Holm-Bonferroni correction.
    Returns adjusted p-values in original order.
    """
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(
        (n - np.arange(n)) * sorted_p
    )

    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_sorted

    return adjusted


# ============================================================
# DESCRIPTIVE CLUSTER PROFILES
# ============================================================

def build_cluster_profiles(data):
    print("\n[2] BUILDING CLUSTER PROFILES")

    results = []

    for k in K_VALUES:
        label_column = f"{PRIMARY_CONFIG}_k{k}"

        for cluster_id, group in data.groupby(label_column):
            row = {
                "configuration": PRIMARY_CONFIG,
                "k": k,
                "cluster": int(cluster_id),
                "customer_count": len(group),
                "customer_percentage": (
                    len(group) / len(data) * 100
                ),
            }

            for feature in DESCRIPTIVE_FEATURES:
                row[f"{feature}_mean"] = group[feature].mean()
                row[f"{feature}_median"] = group[feature].median()
                row[f"{feature}_q25"] = group[feature].quantile(0.25)
                row[f"{feature}_q75"] = group[feature].quantile(0.75)

            results.append(row)

    profiles = pd.DataFrame(results)

    return profiles


# ============================================================
# KRUSKAL-WALLIS AND EFFECT SIZE
# ============================================================

def run_global_tests(data):
    print("\n[3] RUNNING KRUSKAL-WALLIS TESTS")

    results = []

    for k in K_VALUES:
        label_column = f"{PRIMARY_CONFIG}_k{k}"
        groups = data.groupby(label_column)

        for feature in FEATURES:
            samples = [
                group[feature].to_numpy()
                for _, group in groups
            ]

            statistic, p_value = kruskal(*samples)

            n = sum(len(sample) for sample in samples)
            number_of_groups = len(samples)

            # Epsilon-squared effect size.
            epsilon_squared = (
                statistic - number_of_groups + 1
            ) / (n - number_of_groups)

            epsilon_squared = max(0, epsilon_squared)

            results.append({
                "configuration": PRIMARY_CONFIG,
                "k": k,
                "feature": feature,
                "kruskal_h": statistic,
                "p_value": p_value,
                "epsilon_squared": epsilon_squared,
                "significant_005": p_value < 0.05,
            })

            print(
                f"K={k} | {feature:<10} "
                f"H={statistic:.3f} | "
                f"p={p_value:.6g} | "
                f"epsilon²={epsilon_squared:.4f}"
            )

    return pd.DataFrame(results)


# ============================================================
# PAIRWISE MANN-WHITNEY TESTS
# ============================================================

def run_pairwise_tests(data):
    print("\n[4] RUNNING PAIRWISE TESTS")

    results = []

    for k in K_VALUES:
        label_column = f"{PRIMARY_CONFIG}_k{k}"

        cluster_ids = sorted(data[label_column].unique())

        for feature in FEATURES:
            comparisons = []

            for cluster_a, cluster_b in combinations(
                cluster_ids, 2
            ):
                sample_a = data.loc[
                    data[label_column] == cluster_a,
                    feature,
                ].to_numpy()

                sample_b = data.loc[
                    data[label_column] == cluster_b,
                    feature,
                ].to_numpy()

                statistic, p_value = mannwhitneyu(
                    sample_a,
                    sample_b,
                    alternative="two-sided",
                    method="asymptotic",
                )

                # Rank-biserial correlation.
                # Positive means sample A tends to be larger.
                rank_biserial = (
                    2 * statistic / (len(sample_a) * len(sample_b))
                ) - 1

                comparisons.append({
                    "cluster_a": int(cluster_a),
                    "cluster_b": int(cluster_b),
                    "n_a": len(sample_a),
                    "n_b": len(sample_b),
                    "u_statistic": statistic,
                    "p_value": p_value,
                    "rank_biserial": rank_biserial,
                })

            adjusted = holm_adjust([
                item["p_value"] for item in comparisons
            ])

            for item, adjusted_p in zip(
                comparisons, adjusted
            ):
                results.append({
                    "configuration": PRIMARY_CONFIG,
                    "k": k,
                    "feature": feature,
                    **item,
                    "p_adjusted_holm": adjusted_p,
                    "significant_005": adjusted_p < 0.05,
                })

    return pd.DataFrame(results)


# ============================================================
# BUSINESS INTERPRETATION SUPPORT
# ============================================================

def build_business_summary(profiles):
    print("\n[5] BUILDING BUSINESS SUMMARY")

    results = []

    selected = profiles[
        profiles["k"] == 4
    ].copy()

    for _, row in selected.iterrows():
        recency = row["recency_median"]
        frequency = row["frequency_median"]
        monetary = row["monetary_median"]

        results.append({
            "cluster": int(row["cluster"]),
            "customer_count": int(row["customer_count"]),
            "customer_percentage": row["customer_percentage"],
            "recency_median": recency,
            "frequency_median": frequency,
            "monetary_median": monetary,
            "recency_level": (
                "Recent" if recency <= 30
                else "Moderate" if recency <= 90
                else "Long inactive"
            ),
            "frequency_level": (
                "High" if frequency >= 6
                else "Moderate" if frequency >= 3
                else "Low"
            ),
            "monetary_level": (
                "High" if monetary >= 2000
                else "Moderate" if monetary >= 700
                else "Low"
            ),
        })

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    profiles = build_cluster_profiles(data)
    global_tests = run_global_tests(data)
    pairwise_tests = run_pairwise_tests(data)
    business_summary = build_business_summary(profiles)

    print("\n[6] SAVING OUTPUTS")

    outputs = {
        "customer_segment_profiles.csv": profiles,
        "customer_segment_global_tests.csv": global_tests,
        "customer_segment_pairwise_tests.csv": pairwise_tests,
        "customer_segment_business_summary.csv": business_summary,
    }

    for filename, dataframe in outputs.items():
        path = OUTPUT_DIR / filename
        dataframe.to_csv(path, index=False)
        print(f"Saved: {path}")

    print("\n[7] K=4 BUSINESS SUMMARY")
    print(business_summary.to_string(index=False))

    print("\n[8] GLOBAL STATISTICAL TESTS")
    print(global_tests.to_string(index=False))

    print("\n" + "=" * 65)
    print("CUSTOMER SEGMENT VALIDATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
