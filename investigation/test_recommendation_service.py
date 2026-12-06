
from src.ai.recommendation.service import recommend


def main():

    print("\n========== RECOMMENDATION SERVICE TEST ==========")

    # ==========================================
    # 1. TEST VALID INPUT
    # ==========================================

    print("\n[1] TESTING VALID INPUT")

    payload = {
        "products": [
            "21846",
            "21934",
            "22467",
            "22502",
            "22571"
        ],
        "top_n": 5
    }

    response = recommend(payload)

    print("\nService response:")

    for key, value in response.items():
        print(f"{key}: {value}")

    assert response["status"] == "success"

    assert response["recommendation_count"] <= 5

    # ==========================================
    # 2. TEST OUTPUT STRUCTURE
    # ==========================================

    print("\n[2] TESTING RESPONSE STRUCTURE")

    required_fields = {
        "status",
        "model",
        "input_products",
        "recommendation_count",
        "recommendations"
    }

    assert required_fields.issubset(response.keys())

    for item in response["recommendations"]:

        expected_fields = {
            "stock_code",
            "product_name",
            "confidence",
            "lift",
            "support"
        }

        assert expected_fields.issubset(item.keys())

    print("Response structure valid.")

    # ==========================================
    # 3. TEST INVALID INPUT
    # ==========================================

    print("\n[3] TESTING INVALID INPUT")

    invalid_payloads = [
        {},
        {"products": []},
        {"products": ["21846"], "top_n": "five"},
        {"products": ["21846"], "top_n": 0},
        {"products": [None]}
    ]

    for payload in invalid_payloads:

        try:
            recommend(payload)

        except ValueError:
            continue

        raise AssertionError(
            f"Invalid payload accepted: {payload}"
        )

    print("Invalid input validation passed.")

    print("\nRecommendation service test passed!")


if __name__ == "__main__":
    main()
