
from src.ai.recommendation.config import TOP_N

from src.ai.recommendation.artifact_store import (
    load_pipeline_artifacts
)

from src.ai.recommendation.recommender import (
    recommend_products
)

from src.ai.recommendation.product_catalog import (
    attach_product_metadata
)


# Cache loaded model in memory
_LOADED_MODEL = None


def load_model():

    global _LOADED_MODEL

    if _LOADED_MODEL is None:

        print("[INFERENCE] Loading recommendation model...")

        _LOADED_MODEL = load_pipeline_artifacts()

        print("[INFERENCE] Model loaded successfully.")

    return _LOADED_MODEL


def get_recommendations(
    input_products,
    top_n=TOP_N
):
    """
    Generate recommendations using saved artifacts.

    This function does not load the original dataset
    or retrain FP-Growth.
    """

    if not input_products:
        raise ValueError(
            "Input basket cannot be empty."
        )

    model = load_model()

    recommendations = recommend_products(
        input_products=input_products,
        rules=model["rules"],
        top_n=top_n
    )

    enriched_recommendations = attach_product_metadata(
        recommendations,
        model["catalog"]
    )

    return enriched_recommendations


def get_model_metadata():

    model = load_model()

    return model["metadata"]
