
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)


def assess_clustering_readiness(df, feature_cols=None):
    """
    Evaluate dataset suitability for KMeans clustering.
    """

    print("\n" + "=" * 55)
    print("       SIS CLUSTERING READINESS ASSESSMENT")
    print("=" * 55)

    # 1. Select numerical features
    if feature_cols is None:
        feature_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

    if len(feature_cols) < 2:
        print("At least two numerical features are recommended.")
        return {"ready": False}

    # 2. Validate columns
    missing_cols = [
        col for col in feature_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Columns not found: {missing_cols}"
        )

    data = df[feature_cols].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove constant features
    valid_features = [
        col for col in data.columns
        if data[col].nunique(dropna=True) > 1
    ]

    print("\n[1] FEATURE VALIDATION")
    print(f"Selected features : {len(feature_cols)}")
    print(f"Usable features   : {len(valid_features)}")

    if len(valid_features) < 2:
        print("Insufficient feature variation.")
        return {"ready": False}

    data = data[valid_features]

    # 3. Missing values
    print("\n[2] MISSING VALUES")

    missing_count = data.isnull().sum().sum()
    print(f"Missing cells: {missing_count:,}")

    # 4. Sample size
    print("\n[3] SAMPLE SIZE")

    print(f"Observations: {len(data):,}")
    print(f"Features    : {len(valid_features):,}")

    # 5. Duplicate observations
    duplicate_count = data.duplicated().sum()

    print("\n[4] DUPLICATE OBSERVATIONS")
    print(f"Duplicates: {duplicate_count:,}")

    # 6. Readiness decision
    ready = (
        len(data) >= 3
        and len(valid_features) >= 2
        and all(data[col].notna().any() for col in data.columns)
    )

    print("\n[5] READINESS SUMMARY")
    print(f"Clustering readiness: {ready}")

    print("\n" + "=" * 55)

    return {
        "ready": bool(ready),
        "observations": len(data),
        "features": valid_features,
        "missing_values": int(missing_count),
        "duplicate_observations": int(duplicate_count)
    }


def run_kmeans_clustering(
    df,
    feature_cols,
    n_clusters=3,
    random_state=42
):
    """
    Run KMeans and evaluate clustering quality.
    """

    print("\n" + "=" * 55)
    print("          SIS KMEANS CLUSTERING")
    print("=" * 55)

    # 1. Prepare features
    data = df[feature_cols].copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna(axis=1, how="all")

    data = data.loc[
        :,
        data.nunique(dropna=True) > 1
    ]

    if data.shape[1] < 2:
        raise ValueError(
            "At least two variable features are required."
        )

    # 2. Handle missing values
    imputer = SimpleImputer(strategy="median")

    X = imputer.fit_transform(data)

    # 3. Scale features
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # 4. Validate cluster count
    unique_observations = np.unique(
        X_scaled,
        axis=0
    ).shape[0]

    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")

    if n_clusters >= len(X_scaled):
        raise ValueError(
            "Number of clusters must be smaller than sample size."
        )

    if n_clusters > unique_observations:
        raise ValueError(
            "Not enough unique observations for requested clusters."
        )

    # 5. Train KMeans
    print("\n[1] MODEL CONFIGURATION")

    print(f"Observations : {len(X_scaled):,}")
    print(f"Features     : {data.shape[1]}")
    print(f"Clusters     : {n_clusters}")

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    # 6. Cluster distribution
    print("\n[2] CLUSTER DISTRIBUTION")

    cluster_counts = pd.Series(
        labels
    ).value_counts().sort_index()

    print(cluster_counts)

    # 7. Evaluation
    print("\n[3] CLUSTER EVALUATION")

    if len(np.unique(labels)) > 1 and len(np.unique(labels)) < len(labels):

        silhouette = silhouette_score(
            X_scaled,
            labels
        )

        davies_bouldin = davies_bouldin_score(
            X_scaled,
            labels
        )

        print(f"Silhouette Score    : {silhouette:.4f}")
        print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")

    else:
        silhouette = None
        davies_bouldin = None

        print("Clustering metrics cannot be calculated.")

    # 8. Output
    output = df.copy()

    output["cluster"] = pd.Series(
        labels,
        index=data.index
    )

    print("\n[4] CLUSTER SUMMARY")

    summary = output.groupby("cluster")[
        data.columns.tolist()
    ].mean()

    print(summary)

    print("\n" + "=" * 55)

    return {
        "data": output,
        "model": model,
        "silhouette_score": silhouette,
        "davies_bouldin_index": davies_bouldin,
        "cluster_distribution": cluster_counts.to_dict(),
        "cluster_summary": summary
    }
