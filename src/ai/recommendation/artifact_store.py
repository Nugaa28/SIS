
import joblib

from datetime import datetime, timezone
from pathlib import Path

from src.ai.recommendation.config import (
    OUTPUT_DIR,
    MIN_SUPPORT,
    MIN_CONFIDENCE,
    MAX_LEN,
    TOP_N,
    TEST_CUTOFF
)


ARTIFACT_PATH = OUTPUT_DIR / "recommendation_model.joblib"


def save_pipeline_artifacts(pipeline, path=None):
    """
    Save trained recommendation components into one artifact.
    """

    if path is None:
        path = ARTIFACT_PATH

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    required_components = [
        "itemsets",
        "rules",
        "catalog"
    ]

    for component in required_components:
        if component not in pipeline:
            raise ValueError(
                f"Missing pipeline component: {component}"
            )

    if pipeline["rules"].empty:
        raise ValueError("Cannot save empty association rules.")

    if pipeline["catalog"].empty:
        raise ValueError("Cannot save empty product catalog.")

    artifact = {
        "metadata": {
            "model_name": "FP-Growth Recommendation",
            "model_version": "1.0.0",
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "min_support": MIN_SUPPORT,
            "min_confidence": MIN_CONFIDENCE,
            "max_len": MAX_LEN,
            "top_n": TOP_N,
            "test_cutoff": TEST_CUTOFF,
            "itemsets_count": len(pipeline["itemsets"]),
            "rules_count": len(pipeline["rules"]),
            "products_count": len(pipeline["catalog"])
        },

        "itemsets": pipeline["itemsets"],
        "rules": pipeline["rules"],
        "catalog": pipeline["catalog"]
    }

    joblib.dump(
        artifact,
        path,
        compress=3
    )

    print(f"Artifacts saved to: {path}")

    return path


def load_pipeline_artifacts(path=None):
    """
    Load previously saved recommendation artifacts.
    """

    if path is None:
        path = ARTIFACT_PATH

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found: {path}"
        )

    artifact = joblib.load(path)

    required_keys = {
        "metadata",
        "itemsets",
        "rules",
        "catalog"
    }

    missing = required_keys - set(artifact.keys())

    if missing:
        raise ValueError(
            f"Invalid artifact. Missing keys: {missing}"
        )

    if artifact["rules"].empty:
        raise ValueError("Loaded association rules are empty.")

    if artifact["catalog"].empty:
        raise ValueError("Loaded product catalog is empty.")

    print(f"Artifacts loaded from: {path}")

    return {
        "metadata": artifact["metadata"],
        "itemsets": artifact["itemsets"],
        "rules": artifact["rules"],
        "catalog": artifact["catalog"]
    }
