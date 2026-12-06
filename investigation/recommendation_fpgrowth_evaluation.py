
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import (
    fpgrowth,
    association_rules,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/processed_transactions_v3.csv"
)

OUTPUT_DIR = Path(
    "reports/ai_ml/recommendation/fpgrowth/evaluation"
)

CUTOFF_DATE = pd.Timestamp("2010-10-22 13:27:00")

MIN_SUPPORTS = [0.005, 0.01, 0.02]
MIN_CONFIDENCE = 0.20

TOP_K = 5
RANDOM_SEED = 42

ALLOWED_CATEGORIES = [
    "regular_product",
    "special_product",
]


# ============================================================
# 2. DATA PREPARATION
# ============================================================

print("\n[1] LOADING DATA")

df = pd.read_csv(
    DATA_PATH,
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
    },
    parse_dates=["InvoiceDate"],
)

df["Quantity"] = pd.to_numeric(
    df["Quantity"],
    errors="coerce",
)

df["UnitPrice"] = pd.to_numeric(
    df["UnitPrice"],
    errors="coerce",
)

if not pd.api.types.is_bool_dtype(df["is_cancellation"]):

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }

    df["is_cancellation"] = (
        df["is_cancellation"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if df["is_cancellation"].isna().any():
        raise ValueError(
            "Unexpected cancellation values found."
        )

df["InvoiceNo"] = df["InvoiceNo"].str.strip()
df["StockCode"] = df["StockCode"].str.strip()

print(f"Original rows: {len(df):,}")


# ============================================================
# 3. ELIGIBILITY FILTER
# ============================================================

print("\n[2] APPLYING ELIGIBILITY RULES")

mask = (
    df["business_category"].isin(ALLOWED_CATEGORIES)
    & (df["Quantity"] > 0)
    & (df["UnitPrice"] > 0)
    & (~df["is_cancellation"].fillna(True))
    & df["CustomerID"].notna()
    & df["InvoiceNo"].notna()
    & df["InvoiceNo"].ne("")
    & df["StockCode"].notna()
    & df["StockCode"].ne("")
    & df["InvoiceDate"].notna()
)

eligible = df.loc[mask].copy()

print(f"Eligible rows: {len(eligible):,}")


# ============================================================
# 4. INVOICE-LEVEL TEMPORAL SPLIT
# ============================================================

print("\n[3] TEMPORAL SPLIT")

invoice_dates = (
    eligible.groupby("InvoiceNo")["InvoiceDate"]
    .min()
)

train_invoice_ids = set(
    invoice_dates[
        invoice_dates < CUTOFF_DATE
    ].index
)

test_invoice_ids = set(
    invoice_dates[
        invoice_dates >= CUTOFF_DATE
    ].index
)

train = eligible[
    eligible["InvoiceNo"].isin(train_invoice_ids)
].copy()

test = eligible[
    eligible["InvoiceNo"].isin(test_invoice_ids)
].copy()

print(f"Cutoff date       : {CUTOFF_DATE}")
print(f"Training invoices : {len(train_invoice_ids):,}")
print(f"Testing invoices  : {len(test_invoice_ids):,}")

print(f"Training rows     : {len(train):,}")
print(f"Testing rows      : {len(test):,}")

# Validate temporal split.

assert not (
    train_invoice_ids & test_invoice_ids
), "Invoice leakage detected!"

assert (
    len(train_invoice_ids) + len(test_invoice_ids)
    == len(invoice_dates)
), "Some invoices were not assigned."


# ============================================================
# 5. BUILD TRANSACTION BASKETS
# ============================================================

print("\n[4] BUILDING BASKETS")


def build_baskets(data):

    baskets = (
        data.groupby("InvoiceNo")["StockCode"]
        .apply(lambda x: sorted(set(x.dropna())))
    )

    return [
        basket
        for basket in baskets
        if len(basket) > 1
    ]


train_baskets = build_baskets(train)
test_baskets = build_baskets(test)

print(f"Training baskets: {len(train_baskets):,}")
print(f"Testing baskets : {len(test_baskets):,}")


# ============================================================
# 6. PREPARE TEST INPUT AND TARGET
# ============================================================

print("\n[5] PREPARING TEST INPUT AND TARGET")

rng = np.random.default_rng(RANDOM_SEED)

evaluation_cases = []

for basket in test_baskets:

    basket = list(basket)

    rng.shuffle(basket)

    split_index = max(
        1,
        len(basket) // 2,
    )

    split_index = min(
        split_index,
        len(basket) - 1,
    )

    input_items = set(basket[:split_index])
    target_items = set(basket[split_index:])

    evaluation_cases.append({
        "input": input_items,
        "target": target_items,
    })

print(f"Evaluation cases: {len(evaluation_cases):,}")

if not evaluation_cases:
    raise ValueError(
        "No evaluation cases available."
    )


# ============================================================
# 7. BUILD FP-GROWTH TRAINING MATRIX
# ============================================================

print("\n[6] BUILDING TRAINING MATRIX")

encoder = TransactionEncoder()

encoded = encoder.fit(
    train_baskets
).transform(
    train_baskets,
    sparse=True,
)

basket_matrix = pd.DataFrame.sparse.from_spmatrix(
    encoded,
    columns=encoder.columns_,
)

print(f"Training matrix: {basket_matrix.shape}")

fp_catalog = set(encoder.columns_)

print(f"FP-Growth catalog: {len(fp_catalog):,}")


# ============================================================
# 8. POPULARITY BASELINE
# ============================================================

print("\n[7] BUILDING POPULARITY BASELINE")

# Count product occurrences across the same
# multi-product training baskets used by FP-Growth.

training_popularity = (
    pd.Series(
        [
            product
            for basket in train_baskets
            for product in basket
        ],
        dtype="string",
    )
    .value_counts()
    .sort_values(
        ascending=False,
        kind="stable",
    )
)

popular_products = training_popularity.index.tolist()

popularity_catalog = set(popular_products)

print(f"Training baskets: {len(train_baskets):,}")
print(f"Popular products: {len(popular_products):,}")

print("\nTOP 10 POPULAR PRODUCTS")

print(
    training_popularity.head(10).to_string()
)

# Fairness validation:
# Both methods must use exactly the same product catalog.

assert popularity_catalog == fp_catalog, (
    "Popularity and FP-Growth catalogs do not match!"
)

print("\nCatalog validation: PASSED")
print("Both methods use the same training product catalog.")


# ============================================================
# 9. RECOMMENDATION FUNCTIONS
# ============================================================

def recommend_from_rules(
    input_items,
    rules,
    top_k=5,
):

    scores = {}

    applicable_rules = rules[
        rules["antecedents"].apply(
            lambda antecedent: antecedent.issubset(input_items)
        )
    ]

    for _, rule in applicable_rules.iterrows():

        for product in rule["consequents"]:

            if product in input_items:
                continue

            score = (
                float(rule["confidence"]),
                float(rule["lift"]),
                float(rule["support"]),
            )

            if (
                product not in scores
                or score > scores[product]
            ):
                scores[product] = score

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        product
        for product, score in ranked[:top_k]
    ]


def recommend_popular(
    input_items,
    popular_items,
    top_k=5,
):

    recommendations = []

    for product in popular_items:

        if product not in input_items:
            recommendations.append(product)

        if len(recommendations) >= top_k:
            break

    return recommendations


# ============================================================
# 10. EVALUATION FUNCTION
# ============================================================

def evaluate_recommendations(
    recommendation_lists,
    cases,
    catalog_size,
    top_k=5,
):

    if len(recommendation_lists) != len(cases):
        raise ValueError(
            "Recommendation count does not match evaluation cases."
        )

    precision_scores = []
    recall_scores = []
    hit_scores = []

    recommended_catalog = set()

    covered_cases = 0
    total_hits = 0
    total_recommendations = 0

    for recommendations, case in zip(
        recommendation_lists,
        cases,
    ):

        target = case["target"]

        recommended = recommendations[:top_k]

        hits = set(recommended) & target

        # Standard Precision@K.
        # Empty recommendation slots count as non-hits.

        precision = len(hits) / top_k

        recall = (
            len(hits) / len(target)
            if target else 0
        )

        hit = int(len(hits) > 0)

        precision_scores.append(precision)
        recall_scores.append(recall)
        hit_scores.append(hit)

        total_hits += len(hits)
        total_recommendations += len(recommended)

        if recommended:
            covered_cases += 1

        recommended_catalog.update(recommended)

    total_cases = len(cases)

    return {
        "evaluation_cases": total_cases,

        "precision_at_5": float(
            np.mean(precision_scores)
        ),

        "recall_at_5": float(
            np.mean(recall_scores)
        ),

        "hit_rate_at_5": float(
            np.mean(hit_scores)
        ),

        "recommendation_coverage": (
            covered_cases / total_cases
            if total_cases else 0
        ),

        "catalog_coverage": (
            len(recommended_catalog) / catalog_size
            if catalog_size else 0
        ),

        "unique_recommended_products": len(
            recommended_catalog
        ),

        "total_recommendations": total_recommendations,

        "total_hits": total_hits,
    }


# ============================================================
# 11. EVALUATE POPULARITY BASELINE
# ============================================================

print("\n[8] EVALUATING POPULARITY BASELINE")

popularity_recommendations = [
    recommend_popular(
        case["input"],
        popular_products,
        TOP_K,
    )
    for case in evaluation_cases
]

popularity_metrics = evaluate_recommendations(
    popularity_recommendations,
    evaluation_cases,
    len(popularity_catalog),
    TOP_K,
)

results = [{
    "model": "popularity_baseline",
    "min_support": np.nan,
    **popularity_metrics,
}]


# ============================================================
# 12. POPULARITY DIAGNOSTIC
# ============================================================

print("\n[BASELINE DIAGNOSTIC]")

all_popular_recommendations = [
    product
    for recommendations in popularity_recommendations
    for product in recommendations
]

recommendation_counts = Counter(
    all_popular_recommendations
)

print(
    "Total recommendation slots:",
    len(all_popular_recommendations),
)

print(
    "Unique recommended products:",
    len(recommendation_counts),
)

print(
    "Average recommendations per case:",
    round(
        popularity_metrics["total_recommendations"]
        / len(evaluation_cases),
        4,
    ),
)

print(
    "Recommendation coverage:",
    f"{popularity_metrics['recommendation_coverage']:.4f}",
)

print("\nTOP 20 RECOMMENDED PRODUCTS")

for product, count in recommendation_counts.most_common(20):

    print(
        f"{product}: {count:,} recommendations"
    )

print("\nSAMPLE RECOMMENDATIONS")

for i in range(min(10, len(popularity_recommendations))):

    print(
        f"Case {i + 1}:",
        popularity_recommendations[i],
    )


# ============================================================
# 13. EVALUATE FP-GROWTH CONFIGURATIONS
# ============================================================

print("\n[9] EVALUATING FP-GROWTH CONFIGURATIONS")

for min_support in MIN_SUPPORTS:

    print("\n" + "-" * 60)
    print(f"MIN SUPPORT: {min_support}")
    print("-" * 60)

    itemsets = fpgrowth(
        basket_matrix,
        min_support=min_support,
        use_colnames=True,
        max_len=3,
    )

    if len(itemsets) < 2:

        print("Insufficient frequent itemsets.")
        continue

    try:

        rules = association_rules(
            itemsets,
            metric="confidence",
            min_threshold=MIN_CONFIDENCE,
            num_itemsets=len(train_baskets),
        )

    except TypeError:

        rules = association_rules(
            itemsets,
            metric="confidence",
            min_threshold=MIN_CONFIDENCE,
        )

    if rules.empty:

        print("No association rules generated.")
        continue

    print(f"Frequent itemsets: {len(itemsets):,}")
    print(f"Association rules: {len(rules):,}")

    recommendations = [
        recommend_from_rules(
            case["input"],
            rules,
            TOP_K,
        )
        for case in evaluation_cases
    ]

    metrics = evaluate_recommendations(
        recommendations,
        evaluation_cases,
        len(fp_catalog),
        TOP_K,
    )

    results.append({
        "model": "fpgrowth",
        "min_support": min_support,
        "frequent_itemsets": len(itemsets),
        "association_rules": len(rules),
        **metrics,
    })

    print(
        f"Precision@5 : {metrics['precision_at_5']:.4f}"
    )

    print(
        f"Recall@5    : {metrics['recall_at_5']:.4f}"
    )

    print(
        f"Hit Rate@5  : {metrics['hit_rate_at_5']:.4f}"
    )

    print(
        f"Recommendation coverage: "
        f"{metrics['recommendation_coverage']:.4f}"
    )

    print(
        f"Catalog coverage: "
        f"{metrics['catalog_coverage']:.4f}"
    )

    print(
        f"Unique recommended products: "
        f"{metrics['unique_recommended_products']:,}"
    )


# ============================================================
# 14. FINAL RESULTS
# ============================================================

print("\n[10] FINAL EVALUATION RESULTS")

results_df = pd.DataFrame(results)

print(
    results_df.to_string(index=False)
)


# ============================================================
# 15. SAVE RESULTS
# ============================================================

print("\n[11] SAVING RESULTS")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# Main evaluation metrics.

results_df.to_csv(
    OUTPUT_DIR / "recommendation_evaluation_metrics.csv",
    index=False,
)

# Popularity ranking based on training baskets.

popularity_df = (
    training_popularity
    .rename("basket_count")
    .reset_index()
)

popularity_df.to_csv(
    OUTPUT_DIR / "popularity_distribution.csv",
    index=False,
)

# Baseline recommendation frequency.

baseline_diagnostic_df = pd.DataFrame(
    recommendation_counts.most_common(),
    columns=[
        "StockCode",
        "recommendation_count",
    ],
)

baseline_diagnostic_df.to_csv(
    OUTPUT_DIR / "popularity_baseline_diagnostic.csv",
    index=False,
)

print("Saved: recommendation_evaluation_metrics.csv")
print("Saved: popularity_distribution.csv")
print("Saved: popularity_baseline_diagnostic.csv")

print("\nEvaluation completed.")
print(f"Output directory: {OUTPUT_DIR}")
