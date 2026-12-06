
from src.ai.recommendation.pipeline import (
    train_recommendation_pipeline,
    get_recommendations
)


def main():

    print("\n========== SIS RECOMMENDATION PIPELINE ==========")

    # ==========================================
    # 1. TRAIN PIPELINE
    # ==========================================

    pipeline = train_recommendation_pipeline()

    # ==========================================
    # 2. SELECT KNOWN TEST BASKET
    # ==========================================

    print("\n[6] TESTING END-TO-END RECOMMENDATION")

    target_invoice = "528582"

    selected_invoice = next(
        (
            invoice_id
            for invoice_id in pipeline["test_baskets"]
            if str(invoice_id) == target_invoice
        ),
        None
    )

    if selected_invoice is None:
        raise ValueError(
            f"Test invoice {target_invoice} not found."
        )

    test_products = pipeline["test_baskets"][selected_invoice]

    input_products = test_products[:5]

    print("Test invoice:", selected_invoice)
    print("Input products:", input_products)

    # ==========================================
    # 3. GENERATE RECOMMENDATIONS
    # ==========================================

    recommendations = get_recommendations(
        input_products=input_products,
        pipeline=pipeline
    )

    print("\nRecommendations:")

    if recommendations.empty:
        raise AssertionError(
            "Expected recommendations, but none were generated."
        )

    print(recommendations.to_string(index=False))

    # ==========================================
    # 4. VALIDATION
    # ==========================================

    print("\n[7] VALIDATION")

    input_set = set(
        str(product) for product in input_products
    )

    recommended_set = set(
        recommendations["StockCode"].astype(str)
    )

    assert input_set.isdisjoint(recommended_set)

    assert recommendations["ProductName"].notna().all()

    assert len(recommendations) <= 5

    assert recommendations["StockCode"].is_unique

    print("No existing products recommended.")
    print("Product metadata available.")
    print("No duplicate recommendations.")
    print("Top-N constraint passed.")

    print("\nEnd-to-end pipeline test passed!")


if __name__ == "__main__":
    main()
