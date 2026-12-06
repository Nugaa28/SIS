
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

from src.ai.recommendation.product_catalog import (
    build_product_catalog,
    attach_product_metadata
)


def train_recommendation_pipeline():

    print("\n[1] LOADING DATA")

    df = load_eligible_transactions()

    if df.empty:
        raise ValueError("No eligible transactions found.")

    print("Eligible rows:", len(df))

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

    print("\n[3] BUILDING TRANSACTION MATRIX")

    transaction_matrix = build_transaction_matrix(
        train_baskets
    )

    print("Transaction matrix:", transaction_matrix.shape)

    print("\n[4] TRAINING FP-GROWTH")

    itemsets, rules = train_fpgrowth(
        transaction_matrix,
        min_support=MIN_SUPPORT,
        min_confidence=MIN_CONFIDENCE,
        max_len=MAX_LEN
    )

    print("Frequent itemsets:", len(itemsets))
    print("Association rules:", len(rules))

    if rules.empty:
        raise ValueError("No association rules generated.")

    print("\n[5] BUILDING PRODUCT CATALOG")

    catalog = build_product_catalog(df)

    print("Unique products:", len(catalog))

    print("\nRecommendation pipeline training completed!")

    return {
        "itemsets": itemsets,
        "rules": rules,
        "catalog": catalog,
        "transaction_matrix": transaction_matrix,
        "train_baskets": train_baskets,
        "test_baskets": test_baskets
    }


def get_recommendations(
    input_products,
    pipeline,
    top_n=TOP_N
):

    if not input_products:
        raise ValueError("Input basket cannot be empty.")

    recommendations = recommend_products(
        input_products=input_products,
        rules=pipeline["rules"],
        top_n=top_n
    )

    enriched_recommendations = attach_product_metadata(
        recommendations,
        pipeline["catalog"]
    )

    return enriched_recommendations
