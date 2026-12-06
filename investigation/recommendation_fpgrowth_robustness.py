
from pathlib import Path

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
    "reports/ai_ml/recommendation/fpgrowth/robustness"
)

CUTOFF_DATE = pd.Timestamp("2010-10-22 13:27:00")

RANDOM_SEEDS = [7, 21, 42, 100, 2026]

MIN_SUPPORTS = [0.005, 0.01, 0.02]

MIN_CONFIDENCE = 0.20
TOP_K = 5

ALLOWED_CATEGORIES = [
    "regular_product",
    "special_product",
]

METRICS = [
    "precision_at_5",
    "recall_at_5",
    "hit_rate_at_5",
    "recommendation_coverage",
    "catalog_coverage",
]


# ============================================================
# 2. LOAD DATA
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
# 4. TEMPORAL SPLIT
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

assert not (
    train_invoice_ids & test_invoice_ids
), "Invoice leakage detected!"


# ============================================================
# 5. BUILD BASKETS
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
# 6. BUILD SHARED TRAINING CATALOG
# ============================================================

print("\n[5] BUILDING TRAINING MATRIX")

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

fp_catalog = set(encoder.columns_)

print(f"Training matrix: {basket_matrix.shape}")
print(f"Training catalog: {len(fp_catalog):,}")


# ============================================================
# 7. BUILD POPULARITY BASELINE
# ============================================================

print("\n[6] BUILDING POPULARITY BASELINE")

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

assert set(popular_products) == fp_catalog, (
    "Popularity and FP-Growth catalogs do not match!"
)

print(f"Popular products: {len(popular_products):,}")
print("Catalog validation: PASSED")


# ============================================================
# 8. RECOMMENDATION FUNCTIONS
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
# 9. EVALUATION FUNCTION
# ============================================================

def evaluate_recommendations(
    recommendation_lists,
    cases,
    catalog_size,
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

    for recommendations, case in zip(
        recommendation_lists,
        cases,
    ):

        target = case["target"]

        recommended = recommendations[:TOP_K]

        hits = set(recommended) & target

        precision_scores.append(
            len(hits) / TOP_K
        )

        recall_scores.append(
            len(hits) / len(target)
            if target else 0
        )

        hit_scores.append(
            int(len(hits) > 0)
        )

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
    }


# ============================================================
# 10. TRAIN FP-GROWTH MODELS
# ============================================================

print("\n[7] TRAINING FP-GROWTH MODELS")

rules_by_support = {}
model_information = {}

for min_support in MIN_SUPPORTS:

    print(f"\nTraining min_support={min_support}")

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

    rules_by_support[min_support] = rules

    model_information[min_support] = {
        "frequent_itemsets": len(itemsets),
        "association_rules": len(rules),
    }

    print(f"Frequent itemsets: {len(itemsets):,}")
    print(f"Association rules: {len(rules):,}")

if not rules_by_support:
    raise ValueError(
        "No valid FP-Growth models were generated."
    )


# ============================================================
# 11. ROBUSTNESS EVALUATION
# ============================================================

print("\n[8] RUNNING ROBUSTNESS EVALUATION")

all_results = []

for seed in RANDOM_SEEDS:

    print("\n" + "=" * 60)
    print(f"RANDOM SEED: {seed}")
    print("=" * 60)

    rng = np.random.default_rng(seed)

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

        evaluation_cases.append({
            "input": set(basket[:split_index]),
            "target": set(basket[split_index:]),
        })

    print(
        f"Evaluation cases: {len(evaluation_cases):,}"
    )

    # ----------------------------------------
    # POPULARITY BASELINE
    # ----------------------------------------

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
        len(fp_catalog),
    )

    all_results.append({
        "seed": seed,
        "model": "popularity_baseline",
        "min_support": np.nan,
        **popularity_metrics,
    })

    print(
        "Popularity Precision@5:",
        f"{popularity_metrics['precision_at_5']:.4f}",
    )

    # ----------------------------------------
    # FP-GROWTH MODELS
    # ----------------------------------------

    for min_support, rules in rules_by_support.items():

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
        )

        all_results.append({
            "seed": seed,
            "model": "fpgrowth",
            "min_support": min_support,
            "frequent_itemsets": (
                model_information[min_support][
                    "frequent_itemsets"
                ]
            ),
            "association_rules": (
                model_information[min_support][
                    "association_rules"
                ]
            ),
            **metrics,
        })

        print(
            f"FP-Growth {min_support:.3f} | "
            f"Precision: {metrics['precision_at_5']:.4f} | "
            f"Recall: {metrics['recall_at_5']:.4f} | "
            f"Hit Rate: {metrics['hit_rate_at_5']:.4f}"
        )


# ============================================================
# 12. PER-SEED RESULTS
# ============================================================

print("\n[9] PER-SEED RESULTS")

results_df = pd.DataFrame(all_results)

print(
    results_df[
        [
            "seed",
            "model",
            "min_support",
            "precision_at_5",
            "recall_at_5",
            "hit_rate_at_5",
            "recommendation_coverage",
            "catalog_coverage",
        ]
    ].to_string(index=False)
)


# ============================================================
# 13. AGGREGATE ROBUSTNESS RESULTS
# ============================================================

print("\n[10] AGGREGATING RESULTS")

summary_df = (
    results_df
    .groupby(
        ["model", "min_support"],
        dropna=False,
    )[METRICS]
    .agg(["mean", "std"])
)

summary_df.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary_df.columns
]

summary_df = summary_df.reset_index()

print(
    summary_df.to_string(index=False)
)


# ============================================================
# 14. SAVE RESULTS
# ============================================================

print("\n[11] SAVING RESULTS")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

results_df.to_csv(
    OUTPUT_DIR / "robustness_per_seed.csv",
    index=False,
)

summary_df.to_csv(
    OUTPUT_DIR / "robustness_summary.csv",
    index=False,
)

print(
    "Saved: robustness_per_seed.csv"
)

print(
    "Saved: robustness_summary.csv"
)

print("\nRobustness evaluation completed.")
print(f"Output directory: {OUTPUT_DIR}")
