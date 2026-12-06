
import json
from datetime import datetime

import joblib
import pandas as pd
import sklearn

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
)

from .config import (
    PROJECT_ROOT,
    MODEL_DIR,
    REPORT_DIR,
    MODEL_PATH,
    METADATA_PATH,
    FEATURES,
    MODEL_CONFIG,
    PREPROCESSING_CONFIG,
)

from .model import train_segmentation_model
from .preprocessing import validate_rfm


# ============================================================
# DATA CONFIGURATION
# ============================================================

RFM_DATA_PATH = (
    PROJECT_ROOT
    / "reports"
    / "eda"
    / "customer"
    / "tables"
    / "customer_rfm_metrics.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_rfm_data():

    if not RFM_DATA_PATH.exists():
        raise FileNotFoundError(
            f"RFM dataset not found: {RFM_DATA_PATH}"
        )

    data = pd.read_csv(RFM_DATA_PATH)

    required_columns = ["CustomerID"] + FEATURES

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if data["CustomerID"].isna().any():
        raise ValueError("Missing CustomerID detected.")

    if data["CustomerID"].duplicated().any():
        raise ValueError("Duplicate CustomerID detected.")

    X = validate_rfm(data)

    print("\n[1] DATA LOADED")
    print(f"Dataset: {RFM_DATA_PATH}")
    print(f"Customers: {len(data):,}")
    print(f"Features: {FEATURES}")

    return data, X


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(X):

    print("\n[2] TRAINING MODEL")

    model = train_segmentation_model(X)

    print("Training completed.")
    print(f"Algorithm: K-Means")
    print(f"Configuration: {MODEL_CONFIG}")

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, X):

    print("\n[3] MODEL EVALUATION")

    transformed_X = (
        model
        .named_steps["preprocessing"]
        .transform(X)
    )

    labels = model.predict(X)

    silhouette = silhouette_score(
        transformed_X,
        labels
    )

    db_index = davies_bouldin_score(
        transformed_X,
        labels
    )

    metrics = {
        "silhouette_score": float(silhouette),
        "davies_bouldin_index": float(db_index),
    }

    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Index: {db_index:.4f}")

    return labels, metrics


# ============================================================
# CUSTOMER ASSIGNMENTS
# ============================================================

def create_assignments(data, labels):

    assignments = data[
        ["CustomerID"] + FEATURES
    ].copy()

    assignments["cluster"] = labels

    return assignments


# ============================================================
# CLUSTER PROFILING
# ============================================================

def create_cluster_profiles(assignments):

    profiles = (
        assignments
        .groupby("cluster")
        .agg(
            customer_count=("CustomerID", "count"),
            recency_median=("recency", "median"),
            frequency_median=("frequency", "median"),
            monetary_median=("monetary", "median"),
        )
        .reset_index()
    )

    total_customers = profiles["customer_count"].sum()

    profiles["customer_percentage"] = (
        profiles["customer_count"]
        / total_customers
        * 100
    )

    return profiles


# ============================================================
# SAVE MODEL AND REPORTS
# ============================================================

def save_outputs(model, assignments, profiles, metrics):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save trained model
    joblib.dump(model, MODEL_PATH)

    # Save customer assignments
    assignments.to_csv(
        REPORT_DIR / "customer_segment_assignments.csv",
        index=False
    )

    # Save cluster profiles
    profiles.to_csv(
        REPORT_DIR / "customer_segment_profiles.csv",
        index=False
    )

    # Save metadata
    metadata = {
        "model_name": "Customer Segmentation",
        "algorithm": "KMeans",
        "created_at": datetime.now().isoformat(),
        "dataset": str(RFM_DATA_PATH),
        "total_customers": len(assignments),
        "features": FEATURES,
        "model_config": MODEL_CONFIG,
        "preprocessing_config": PREPROCESSING_CONFIG,
        "evaluation_metrics": metrics,
        "sklearn_version": sklearn.__version__,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n[4] OUTPUT SAVED")
    print(f"Model: {MODEL_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print(f"Assignments: {REPORT_DIR / 'customer_segment_assignments.csv'}")
    print(f"Profiles: {REPORT_DIR / 'customer_segment_profiles.csv'}")


# ============================================================
# MAIN
# ============================================================

def main():

    data, X = load_rfm_data()

    model = train_model(X)

    labels, metrics = evaluate_model(model, X)

    assignments = create_assignments(
        data,
        labels
    )

    profiles = create_cluster_profiles(
        assignments
    )

    save_outputs(
        model,
        assignments,
        profiles,
        metrics
    )

    print("\n[5] CLUSTER DISTRIBUTION")
    print(profiles.to_string(index=False))

    print("\nCUSTOMER SEGMENTATION TRAINING COMPLETED.")


if __name__ == "__main__":
    main()
