
from pathlib import Path

from src.ai.recommendation.pipeline import (
    train_recommendation_pipeline,
    get_recommendations
)

from src.ai.recommendation.artifact_store import (
    save_pipeline_artifacts,
    load_pipeline_artifacts
)


def main():

    print("\n========== ARTIFACT PERSISTENCE TEST ==========")

    # ==========================================
    # 1. TRAIN PIPELINE
    # ==========================================

    print("\n[1] TRAINING PIPELINE")

    pipeline = train_recommendation_pipeline()

    # ==========================================
    # 2. GENERATE ORIGINAL RECOMMENDATION
    # ==========================================

    print("\n[2] GENERATING ORIGINAL RECOMMENDATION")

    test_invoice = "528582"

    selected_invoice = next(
        (
            invoice_id
            for invoice_id in pipeline["test_baskets"]
            if str(invoice_id) == test_invoice
        ),
        None
    )

    if selected_invoice is None:
        raise ValueError(
            f"Invoice {test_invoice} not found."
        )

    input_products = (
        pipeline["test_baskets"][selected_invoice][:5]
    )

    original_result = get_recommendations(
        input_products,
        pipeline
    )

    print(original_result.to_string(index=False))

    if original_result.empty:
        raise AssertionError(
            "Original recommendation is empty."
        )

    # ==========================================
    # 3. SAVE ARTIFACTS
    # ==========================================

    print("\n[3] SAVING ARTIFACTS")

    artifact_path = save_pipeline_artifacts(
        pipeline
    )

    assert Path(artifact_path).exists()

    # ==========================================
    # 4. LOAD ARTIFACTS
    # ==========================================

    print("\n[4] LOADING ARTIFACTS")

    loaded_pipeline = load_pipeline_artifacts(
        artifact_path
    )

    print("\nArtifact metadata:")
    for key, value in loaded_pipeline["metadata"].items():
        print(f"{key}: {value}")

    # ==========================================
    # 5. GENERATE RECOMMENDATION FROM LOADED MODEL
    # ==========================================

    print("\n[5] GENERATING RECOMMENDATION FROM LOADED MODEL")

    loaded_result = get_recommendations(
        input_products,
        loaded_pipeline
    )

    print(loaded_result.to_string(index=False))

    # ==========================================
    # 6. VALIDATE CONSISTENCY
    # ==========================================

    print("\n[6] VALIDATION")

    assert original_result.equals(
        loaded_result
    ), "Loaded model produces different recommendations."

    assert loaded_pipeline["metadata"]["rules_count"] == 5548

    assert loaded_pipeline["metadata"]["products_count"] == 4008

    print("Artifact exists.")
    print("Artifact loaded successfully.")
    print("Recommendation output is identical.")
    print("Metadata validation passed.")

    print("\nArtifact persistence test passed!")


if __name__ == "__main__":
    main()
