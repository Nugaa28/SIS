
import pandas as pd

from src.ai.recommendation.config import (
    MIN_SUPPORT,
    MIN_CONFIDENCE,
    MAX_LEN,
    TOP_N,
    TEST_CUTOFF
)

from src.ai.recommendation.data_loader import (
    load_eligible_transactions
)

from src.ai.recommendation.basket_builder import (
    split_baskets_temporally,
    filter_multi_product_baskets
)

from src.ai.recommendation.model import (
    build_transaction_matrix,
    train_fpgrowth
)

from src.ai.recommendation.recommender import (
    recommend_products
)


def main():

    # ==========================================
    # 1. LOAD DATA
    # ==========================================

    print("\n[1] LOADING DATA")

    df = load_eligible_transactions()

    print("Eligible rows:", len(df))

    if df.empty:
        raise ValueError("No eligible transactions found.")

    # ==========================================
    # 2. BUILD AND SPLIT BASKETS
    # ==========================================

    print("\n[2] BUILDING BASKETS")

    train_baskets, test_baskets = split_baskets_temporally(
        df,
        cutoff=TEST_CUTOFF
    )

    train_baskets = filter_multi_product_baskets(
        train_baskets
    )

    test_baskets = filter_multi_product_baskets(
        test_baskets
    )

    print("Training baskets:", len(train_baskets))
    print("Testing baskets:", len(test_baskets))

    if not train_baskets:
        raise ValueError("No training baskets available.")

    if not test_baskets:
        raise ValueError("No testing baskets available.")

    # ==========================================
    # 3. TRAIN FP-GROWTH
    # ==========================================

    print("\n[3] TRAINING FP-GROWTH")

    matrix = build_transaction_matrix(
        train_baskets
    )

    itemsets, rules = train_fpgrowth(
        matrix,
        min_support=MIN_SUPPORT,
        min_confidence=MIN_CONFIDENCE,
        max_len=MAX_LEN
    )

    print("Transaction matrix:", matrix.shape)
    print("Frequent itemsets:", len(itemsets))
    print("Association rules:", len(rules))

    if rules.empty:
        raise ValueError("No association rules generated.")

    # ==========================================
    # 4. TEST RECOMMENDER
    # ==========================================

    print("\n[4] TESTING RECOMMENDER")

    selected_invoice = None
    selected_products = None
    recommendations = None

    successful_baskets = 0
    total_baskets = len(test_baskets)

    # Search all test baskets
    for invoice_id, products in test_baskets.items():

        # Use the first five products as input
        input_products = products[:5]

        candidate_recommendations = recommend_products(
            input_products=input_products,
            rules=rules,
            top_n=TOP_N
        )

        if not candidate_recommendations.empty:

            successful_baskets += 1

            # Save the first successful example
            if recommendations is None:
                selected_invoice = invoice_id
                selected_products = input_products
                recommendations = candidate_recommendations

    # ==========================================
    # 5. DISPLAY RESULTS
    # ==========================================

    print("\n[5] RECOMMENDATION RESULTS")

    print("Total testing baskets:", total_baskets)
    print("Baskets with recommendations:", successful_baskets)

    recommendation_rate = (
        successful_baskets / total_baskets * 100
    )

    print(
        f"Recommendation availability: "
        f"{recommendation_rate:.2f}%"
    )

    if recommendations is None:

        recommendations = pd.DataFrame(
            columns=[
                "StockCode",
                "confidence",
                "lift",
                "support"
            ]
        )

        print("\nNo recommendations found in testing baskets.")

    else:

        print("\nSelected test invoice:", selected_invoice)
        print("Input products:", selected_products)

        print("\nRecommendations:")
        print(recommendations.to_string(index=False))

    # ==========================================
    # 6. VALIDATION
    # ==========================================

    print("\n[6] VALIDATION")

    if recommendations.empty:

        print(
            "No recommendation example available. "
            "Functional validation cannot be completed."
        )

    else:

        input_set = set(
            str(product) for product in selected_products
        )

        recommended_set = set(
            recommendations["StockCode"].astype(str)
        )

        # Check existing products
        assert input_set.isdisjoint(recommended_set), (
            "Existing basket products were recommended again."
        )

        # Check maximum recommendation count
        assert len(recommendations) <= TOP_N, (
            "Recommendation count exceeds TOP_N."
        )

        # Check duplicate recommendations
        assert len(recommended_set) == len(recommendations), (
            "Duplicate recommendations detected."
        )

        # Check ranking order
        if len(recommendations) > 1:

            ranking = recommendations[
                ["confidence", "lift", "support"]
            ].to_numpy()

            assert all(
                tuple(ranking[i]) >= tuple(ranking[i + 1])
                for i in range(len(ranking) - 1)
            ), "Recommendation ranking is incorrect."

        print("No existing products recommended.")
        print("Recommendation count:", len(recommendations))
        print("Maximum allowed:", TOP_N)
        print("No duplicate recommendations.")
        print("Ranking validation passed.")

    print("\nRecommendation test completed!")


if __name__ == "__main__":
    main()
