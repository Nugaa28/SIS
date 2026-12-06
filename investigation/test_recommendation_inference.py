
from src.ai.recommendation.inference import (
    get_recommendations,
    get_model_metadata
)


def main():

    print("\n========== SIS RECOMMENDATION INFERENCE ==========")

    # ==========================================
    # 1. LOAD MODEL METADATA
    # ==========================================

    print("\n[1] MODEL METADATA")

    metadata = get_model_metadata()

    for key, value in metadata.items():
        print(f"{key}: {value}")

    # ==========================================
    # 2. PROVIDE INPUT BASKET
    # ==========================================

    print("\n[2] INPUT BASKET")

    input_products = [
        "21846",
        "21934",
        "22467",
        "22502",
        "22571"
    ]

    print("Input products:", input_products)

    # ==========================================
    # 3. GENERATE RECOMMENDATIONS
    # ==========================================

    print("\n[3] GENERATING RECOMMENDATIONS")

    recommendations = get_recommendations(
        input_products=input_products
    )

    if recommendations.empty:
        print("No recommendations available.")

    else:
        print(recommendations.to_string(index=False))

    # ==========================================
    # 4. VALIDATION
    # ==========================================

    print("\n[4] VALIDATION")

    if not recommendations.empty:

        input_set = set(input_products)

        recommended_set = set(
            recommendations["StockCode"].astype(str)
        )

        assert input_set.isdisjoint(recommended_set)

        assert recommendations["ProductName"].notna().all()

        assert recommendations["StockCode"].is_unique

        assert len(recommendations) <= 5

        print("No existing products recommended.")
        print("Product metadata available.")
        print("No duplicate recommendations.")
        print("Top-N constraint passed.")

    # ==========================================
    # 5. TEST MODEL CACHE
    # ==========================================

    print("\n[5] TESTING MODEL CACHE")

    second_result = get_recommendations(
        input_products=input_products
    )

    assert recommendations.equals(second_result)

    print("Second inference output is identical.")
    print("Model cache validation passed.")

    print("\nInference test completed!")


if __name__ == "__main__":
    main()
