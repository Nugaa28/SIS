
from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "segmentation"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ai_ml"
    / "segmentation"
)

MODEL_PATH = (
    MODEL_DIR
    / "customer_segmentation.joblib"
)

METADATA_PATH = (
    MODEL_DIR
    / "metadata.json"
)

# ============================================================
# MODEL CONFIGURATION
# ============================================================

FEATURES = [
    "recency",
    "frequency",
    "monetary",
]

MODEL_CONFIG = {
    "algorithm": "lloyd",
    "n_clusters": 4,
    "random_state": 42,
    "n_init": 20,
}

PREPROCESSING_CONFIG = {
    "transformation": "log1p",
    "scaler": "RobustScaler",
}

# ============================================================
# VALIDATION
# ============================================================

BASELINE_K = 2
