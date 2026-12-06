
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

METRICS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "eda"
    / "customer"
    / "tables"
    / "customer_rfm_metrics.csv"
)

RFM_PATH = (
    PROJECT_ROOT
    / "reports"
    / "eda"
    / "customer"
    / "tables"
    / "customer_rfm_scored.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "eda"
    / "customer"
    / "clustering"
    / "profiling"
)

FEATURES = [
    "recency",
    "frequency",
    "monetary",
]

K_VALUES = [2, 3, 4]

RANDOM_STATE = 42
N_INIT = 20


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\n[1] LOADING CUSTOMER DATA")

    metrics = pd.read_csv(METRICS_PATH)
    rfm = pd.read_csv(RFM_PATH)

    if metrics["CustomerID"].duplicated().any():
        raise ValueError(
            "Duplicate CustomerID found in customer metrics."
        )

    if rfm["CustomerID"].duplicated().any():
        raise ValueError(
            "Duplicate CustomerID found in RFM scored data."
        )

    data = metrics.merge(
        rfm[
            [
                "CustomerID",
                "R_score",
                "F_score",
                "M_score",
                "RFM_score",
                "RFM_total_score",
            ]
        ],
        on="CustomerID",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(metrics):
        raise ValueError(
            "Customer metrics and RFM scored data do not match."
        )

    X = data[FEATURES].copy()

    if X.isna().any().any():
        raise ValueError(
            "Missing values found in RFM features."
        )

    if (X < 0).any().any():
        raise ValueError(
            "Negative values found in RFM features."
        )

    print(f"Customers loaded: {len(data):,}")

    return data, X


# ============================================================
# PREPROCESSING
# ============================================================

def prepare_configurations(X):

    print("\n[2] PREPARING CONFIGURATIONS")

    log_data = np.log1p(X)

    configurations = {
        "log_standard": StandardScaler().fit_transform(
            log_data
        ),
        "log_robust": RobustScaler().fit_transform(
            log_data
        ),
    }

    for name, matrix in configurations.items():

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"Invalid transformed values: {name}"
            )

        print(f"{name}: {matrix.shape}")

    return configurations


# ============================================================
# CLUSTER PROFILING
# ============================================================

def profile_cluster(data, labels, configuration, k):

    assigned = data.copy()

    label_column = f"{configuration}_k{k}"

    assigned[label_column] = labels

    profile = (
        assigned.groupby(label_column)
        .agg(
            customer_count=("CustomerID", "count"),

            recency_mean=("recency", "mean"),
            recency_median=("recency", "median"),

            frequency_mean=("frequency", "mean"),
            frequency_median=("frequency", "median"),

            monetary_mean=("monetary", "mean"),
            monetary_median=("monetary", "median"),

            r_score_mean=("R_score", "mean"),
            f_score_mean=("F_score", "mean"),
            m_score_mean=("M_score", "mean"),

            rfm_total_mean=("RFM_total_score", "mean"),
            rfm_total_median=("RFM_total_score", "median"),
        )
        .reset_index()
        .rename(
            columns={label_column: "cluster"}
        )
    )

    profile["configuration"] = configuration
    profile["k"] = k

    profile["customer_percentage"] = (
        profile["customer_count"]
        / len(assigned)
        * 100
    )

    return assigned, profile


# ============================================================
# EXPERIMENT
# ============================================================

def run_experiments(data, configurations):

    print("\n[3] RUNNING CLUSTER PROFILING")

    all_assignments = data[
        ["CustomerID"]
    ].copy()

    all_profiles = []
    all_evaluations = []

    cluster_labels = {}

    for configuration, X in configurations.items():

        print(f"\nConfiguration: {configuration}")

        for k in K_VALUES:

            model = KMeans(
                n_clusters=k,
                random_state=RANDOM_STATE,
                n_init=N_INIT,
            )

            labels = model.fit_predict(X)

            silhouette = silhouette_score(
                X,
                labels,
            )

            db_index = davies_bouldin_score(
                X,
                labels,
            )

            counts = pd.Series(labels).value_counts()

            assigned, profile = profile_cluster(
                data,
                labels,
                configuration,
                k,
            )

            label_column = f"{configuration}_k{k}"

            all_assignments[label_column] = labels

            all_profiles.append(profile)

            cluster_labels[(configuration, k)] = labels

            all_evaluations.append(
                {
                    "configuration": configuration,
                    "k": k,
                    "silhouette_score": silhouette,
                    "davies_bouldin_index": db_index,
                    "smallest_cluster": int(counts.min()),
                    "largest_cluster": int(counts.max()),
                    "smallest_cluster_pct": (
                        counts.min() / len(labels) * 100
                    ),
                    "largest_cluster_pct": (
                        counts.max() / len(labels) * 100
                    ),
                }
            )

            print(
                f"K={k} | "
                f"Silhouette={silhouette:.4f} | "
                f"DBI={db_index:.4f}"
            )

    profiles = pd.concat(
        all_profiles,
        ignore_index=True,
    )

    evaluations = pd.DataFrame(
        all_evaluations
    )

    return (
        all_assignments,
        profiles,
        evaluations,
        cluster_labels,
    )


# ============================================================
# SCALER AGREEMENT
# ============================================================

def evaluate_scaler_agreement(cluster_labels):

    print("\n[4] SCALER AGREEMENT")

    rows = []

    for k in K_VALUES:

        standard_labels = cluster_labels[
            ("log_standard", k)
        ]

        robust_labels = cluster_labels[
            ("log_robust", k)
        ]

        ari = adjusted_rand_score(
            standard_labels,
            robust_labels,
        )

        rows.append(
            {
                "k": k,
                "adjusted_rand_index": ari,
            }
        )

        print(
            f"K={k} | Adjusted Rand Index={ari:.4f}"
        )

    return pd.DataFrame(rows)


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    assignments,
    profiles,
    evaluations,
    agreement,
):

    print("\n[5] SAVING OUTPUTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    assignments.to_csv(
        OUTPUT_DIR / "customer_cluster_assignments.csv",
        index=False,
    )

    profiles.to_csv(
        OUTPUT_DIR / "customer_cluster_profiles.csv",
        index=False,
    )

    evaluations.to_csv(
        OUTPUT_DIR / "customer_cluster_evaluations.csv",
        index=False,
    )

    agreement.to_csv(
        OUTPUT_DIR / "scaler_agreement.csv",
        index=False,
    )

    print("Saved:")
    print("- customer_cluster_assignments.csv")
    print("- customer_cluster_profiles.csv")
    print("- customer_cluster_evaluations.csv")
    print("- scaler_agreement.csv")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("       SIS CUSTOMER CLUSTER PROFILING")
    print("=" * 70)

    data, X = load_data()

    configurations = prepare_configurations(X)

    (
        assignments,
        profiles,
        evaluations,
        cluster_labels,
    ) = run_experiments(
        data,
        configurations,
    )

    agreement = evaluate_scaler_agreement(
        cluster_labels
    )

    save_outputs(
        assignments,
        profiles,
        evaluations,
        agreement,
    )

    print("\n[6] CLUSTER PROFILES")

    print(
        profiles.sort_values(
            ["configuration", "k", "cluster"]
        ).to_string(index=False)
    )

    print("\n[7] SCALER AGREEMENT")

    print(agreement.to_string(index=False))

    print("\n" + "=" * 70)
    print("CUSTOMER CLUSTER PROFILING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
