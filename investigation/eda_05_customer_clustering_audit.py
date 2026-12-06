
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering_analysis import assess_clustering_readiness


# ============================================================
# CONFIGURATION
# ============================================================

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
    / "audit"
)

FEATURES = [
    "recency",
    "frequency",
    "monetary",
]


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    print("=" * 65)
    print("       SIS CUSTOMER CLUSTERING READINESS AUDIT")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. LOAD CUSTOMER METRICS
    # --------------------------------------------------------

    print("\n[1] LOADING CUSTOMER METRICS")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    print(f"Customer count: {len(df):,}")

    # --------------------------------------------------------
    # 2. FEATURE VALIDATION
    # --------------------------------------------------------

    print("\n[2] FEATURE VALIDATION")

    missing_features = [
        col for col in FEATURES
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    feature_data = df[FEATURES].copy()

    print(feature_data.info())

    # --------------------------------------------------------
    # 3. DESCRIPTIVE STATISTICS
    # --------------------------------------------------------

    print("\n[3] FEATURE DISTRIBUTION")

    distribution = feature_data.describe().T

    distribution["skewness"] = (
        feature_data.skew()
    )

    distribution["kurtosis"] = (
        feature_data.kurtosis()
    )

    print(distribution.to_string())

    distribution.to_csv(
        OUTPUT_DIR / "feature_distribution.csv"
    )

    # --------------------------------------------------------
    # 4. CORRELATION ANALYSIS
    # --------------------------------------------------------

    print("\n[4] FEATURE CORRELATION")

    correlation = feature_data.corr(
        method="spearman"
    )

    print(correlation.to_string())

    correlation.to_csv(
        OUTPUT_DIR / "feature_correlation.csv"
    )

    # --------------------------------------------------------
    # 5. OUTLIER AUDIT USING IQR
    # --------------------------------------------------------

    print("\n[5] OUTLIER AUDIT")

    outlier_rows = []

    for column in FEATURES:

        q1 = feature_data[column].quantile(0.25)
        q3 = feature_data[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (feature_data[column] < lower_bound)
            | (feature_data[column] > upper_bound)
        )

        outlier_rows.append(
            {
                "feature": column,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "outlier_count": int(outliers.sum()),
                "outlier_percentage": (
                    outliers.mean() * 100
                ),
            }
        )

    outlier_summary = pd.DataFrame(outlier_rows)

    print(outlier_summary.to_string(index=False))

    outlier_summary.to_csv(
        OUTPUT_DIR / "outlier_audit.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 6. CLUSTERING READINESS
    # --------------------------------------------------------

    print("\n[6] CLUSTERING READINESS")

    readiness = assess_clustering_readiness(
        df,
        feature_cols=FEATURES,
    )

    readiness_summary = pd.DataFrame(
        [
            {
                "ready": readiness.get("ready"),
                "observations": readiness.get("observations"),
                "features": len(
                    readiness.get("features", [])
                ),
                "missing_values": readiness.get("missing_values"),
                "duplicate_observations": readiness.get(
                    "duplicate_observations"
                ),
            }
        ]
    )

    readiness_summary.to_csv(
        OUTPUT_DIR / "clustering_readiness.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 7. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n[7] AUDIT OUTPUT")

    print(f"Output directory: {OUTPUT_DIR}")

    print("\nFiles generated:")
    print("- feature_distribution.csv")
    print("- feature_correlation.csv")
    print("- outlier_audit.csv")
    print("- clustering_readiness.csv")

    print("\n" + "=" * 65)
    print("CUSTOMER CLUSTERING AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
