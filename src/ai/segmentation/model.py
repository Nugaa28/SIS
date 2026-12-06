
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from .config import MODEL_CONFIG
from .preprocessing import build_preprocessing_pipeline


def build_segmentation_model():
    """
    Build a reusable customer segmentation pipeline.
    """

    preprocessing = build_preprocessing_pipeline()

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("clustering", KMeans(**MODEL_CONFIG))
    ])

    return model


def train_segmentation_model(data):
    """
    Train the segmentation model using RFM features.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    model = build_segmentation_model()

    model.fit(data)

    return model
