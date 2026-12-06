
from src.ai.recommendation.inference import (
    get_recommendations
)


def recommend(payload):
    """
    Standard Recommendation Service Interface.

    Input:
        {
            "products": ["21846", "21934"],
            "top_n": 5
        }

    Output:
        {
            "status": "success",
            "recommendations": [...]
        }
    """

    # ==========================================
    # 1. VALIDATE INPUT
    # ==========================================

    if not isinstance(payload, dict):
        raise ValueError("Payload must be a dictionary.")

    products = payload.get("products")
    top_n = payload.get("top_n", 5)

    if not isinstance(products, list) or not products:
        raise ValueError(
            "Products must be a non-empty list."
        )

    if not all(
        isinstance(product, str) and product.strip()
        for product in products
    ):
        raise ValueError(
            "Every product code must be a non-empty string."
        )

    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise ValueError("top_n must be an integer.")

    if not 1 <= top_n <= 20:
        raise ValueError("top_n must be between 1 and 20.")

    products = list(dict.fromkeys(
        product.strip() for product in products
    ))

    # ==========================================
    # 2. GENERATE RECOMMENDATIONS
    # ==========================================

    result = get_recommendations(
        input_products=products,
        top_n=top_n
    )

    # ==========================================
    # 3. FORMAT OUTPUT
    # ==========================================

    recommendations = []

    for _, row in result.iterrows():

        recommendations.append({
            "stock_code": str(row["StockCode"]),
            "product_name": str(row["ProductName"]),
            "confidence": float(row["confidence"]),
            "lift": float(row["lift"]),
            "support": float(row["support"])
        })

    # ==========================================
    # 4. RETURN STANDARD RESPONSE
    # ==========================================

    return {
        "status": "success",
        "model": "FP-Growth Recommendation",
        "input_products": products,
        "recommendation_count": len(recommendations),
        "recommendations": recommendations
    }
