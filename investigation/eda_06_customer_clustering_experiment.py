
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = (
    PROJECT_ROOT
    / "reports"
    / "eda"
    / "customer"
    / "tables"
    / "customer_rfm_metrics.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "eda"
    / "customer"
    / "clustering"
    / "experiments"
)

FEATURES = [
    "recency",
    "frequency",
    "monetary",
]

K_VALUES = range(2, 9)
RANDOM_STATE = 42
N_INIT = 20


# ============================================================
# LOAD DATA
# ============================================================

def load_customer_data():

    print("\n[1] LOADING CUSTOMER DATA")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    missing = [
        col for col in FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    data = df[FEATURES].copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if data.isna().any().any():
        raise ValueError(
            "Missing or infinite values found in RFM features."
        )

    if (data < 0).any().any():
        raise ValueError(
            "RFM features must be non-negative for log1p."
        )

    print(f"Customers: {len(data):,}")
    print(f"Features : {len(FEATURES)}")

    return df, data


# ============================================================
# PREPROCESSING CONFIGURATIONS
# ============================================================

def prepare_experiments(data):

    print("\n[2] PREPARING EXPERIMENT CONFIGURATIONS")

    configurations = {}

    # A. Raw features + StandardScaler
    raw_standard = StandardScaler().fit_transform(data)

    configurations["raw_standard"] = raw_standard

    # B. Log1p + StandardScaler
    log_data = np.log1p(data)

    log_standard = StandardScaler().fit_transform(log_data)

    configurations["log_standard"] = log_standard

    # C. Log1p + RobustScaler
    log_robust = RobustScaler().fit_transform(log_data)

    configurations["log_robust"] = log_robust

    for name, matrix in configurations.items():

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"Invalid values detected in {name}."
            )

        print(
            f"{name}: {matrix.shape[0]:,} observations, "
            f"{matrix.shape[1]} features"
        )

    return configurations


# ============================================================
# K-MEANS EXPERIMENT
# ============================================================

def evaluate_configuration(name, X):

    print(f"\n[3] EXPERIMENT: {name}")

    results = []

    unique_observations = np.unique(
        X,
        axis=0,
    ).shape[0]

    for k in K_VALUES:

        if k >= unique_observations:
            continue

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=N_INIT,
        )

        labels = model.fit_predict(X)

        cluster_counts = pd.Series(labels).value_counts()

        silhouette = silhouette_score(
            X,
            labels,
        )

        db_index = davies_bouldin_score(
            X,
            labels,
        )

        result = {
            "configuration": name,
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": silhouette,
            "davies_bouldin_index": db_index,
            "smallest_cluster": int(cluster_counts.min()),
            "largest_cluster": int(cluster_counts.max()),
            "smallest_cluster_pct": (
                cluster_counts.min() / len(labels) * 100
            ),
            "largest_cluster_pct": (
                cluster_counts.max() / len(labels) * 100
            ),
        }

        results.append(result)

        print(
            f"K={k} | "
            f"Silhouette={silhouette:.4f} | "
            f"DBI={db_index:.4f} | "
            f"Smallest cluster={cluster_counts.min():,} | "
            f"Largest cluster={cluster_counts.max():,}"
        )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("       SIS CUSTOMER CLUSTERING EXPERIMENT")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Load
    original_df, data = load_customer_data()

    # 2. Prepare configurations
    configurations = prepare_experiments(data)

    # 3. Evaluate all configurations
    all_results = []

    for name, X in configurations.items():

        results = evaluate_configuration(
            name,
            X,
        )

        all_results.extend(results)

    # 4. Save results
    results_df = pd.DataFrame(all_results)

    output_path = (
        OUTPUT_DIR
        / "customer_clustering_experiment_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    # 5. Display ranking
    print("\n[4] EXPERIMENT RESULTS")

    ranked = results_df.sort_values(
        [
            "silhouette_score",
            "davies_bouldin_index",
        ],
        ascending=[
            False,
            True,
        ],
    )

    print(
        ranked.to_string(index=False)
    )

    print("\n[5] OUTPUT")

    print(f"Results saved: {output_path}")

    print("\n" + "=" * 70)
    print("CUSTOMER CLUSTERING EXPERIMENT COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
