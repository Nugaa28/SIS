
import numpy as np
import pandas as pd

from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.pipeline import Pipeline

from .config import FEATURES


# ============================================================
# RFM DATA VALIDATION
# ============================================================

def validate_rfm(data):

    # Check input type
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    # Check empty dataset
    if data.empty:
        raise ValueError(
            "Input dataset is empty."
        )

    # Check required columns
    missing = [
        col for col in FEATURES
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing RFM features: {missing}"
        )

    # Select RFM features
    X = data[FEATURES].copy()

    # Convert features to numeric
    for col in FEATURES:
        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    # Check missing and non-numeric values
    if X.isna().any().any():

        invalid_columns = X.columns[
            X.isna().any()
        ].tolist()

        raise ValueError(
            f"Missing or non-numeric values detected: {invalid_columns}"
        )

    # Check infinite values
    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Infinite values detected in RFM features."
        )

    # Check negative values
    if (X < 0).any().any():

        raise ValueError(
            "RFM values must be non-negative."
        )

    # Check integer constraints
    integer_features = [
        "recency",
        "frequency",
    ]

    for col in integer_features:

        if not (X[col] % 1 == 0).all():

            raise ValueError(
                f"{col} must contain integer values."
            )

    # Frequency must be positive
    if (X["frequency"] <= 0).any():

        raise ValueError(
            "Frequency must be greater than zero."
        )

    # Monetary must be positive
    if (X["monetary"] <= 0).any():

        raise ValueError(
            "Monetary must be greater than zero."
        )

    return X.astype(float)


# ============================================================
# PREPROCESSING PIPELINE
# ============================================================

def build_preprocessing_pipeline():

    return Pipeline([
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                validate=True
            )
        ),
        (
            "scaler",
            RobustScaler()
        )
    ])
