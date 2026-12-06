
from pathlib import Path

import numpy as np
import pandas as pd

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/processed_transactions_v3.csv"
)

OUTPUT_DIR = Path(
    "reports/ai_ml/recommendation/fpgrowth"
)

CUTOFF_DATE = pd.Timestamp("2010-10-22 13:27:00")

MIN_SUPPORTS = [0.005, 0.01, 0.02]
MIN_CONFIDENCE = 0.20

ALLOWED_CATEGORIES = [
    "regular_product",
    "special_product",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def format_itemset(itemset, descriptions):

    names = []

    for code in sorted(itemset):

        description = descriptions.get(
            code,
            "Unknown product",
        )

        names.append(f"{code}: {description}")

    return " | ".join(names)


def calculate_rule_summary(rules):

    if rules.empty:
        return {
            "total_rules": 0,
            "mean_confidence": np.nan,
            "mean_lift": np.nan,
            "max_lift": np.nan,
            "rules_lift_above_1": 0,
        }

    return {
        "total_rules": len(rules),
        "mean_confidence": rules["confidence"].mean(),
        "mean_lift": rules["lift"].mean(),
        "max_lift": rules["lift"].max(),
        "rules_lift_above_1": int(
            (rules["lift"] > 1).sum()
        ),
    }


# ============================================================
# LOAD DATA
# ============================================================

print_section("[1] LOADING DATA")

df = pd.read_csv(
    DATA_PATH,
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
    },
    parse_dates=["InvoiceDate"],
)

print(f"Original rows: {len(df):,}")


# ============================================================
# VALIDATE COLUMNS
# ============================================================

required_columns = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "UnitPrice",
    "CustomerID",
    "InvoiceDate",
    "business_category",
    "is_cancellation",
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )


# ============================================================
# APPLY ELIGIBILITY RULES
# ============================================================

print_section("[2] APPLYING ELIGIBILITY RULES")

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
            "Unexpected is_cancellation values."
        )

df["InvoiceNo"] = df["InvoiceNo"].str.strip()
df["StockCode"] = df["StockCode"].str.strip()

eligible_mask = (
    df["business_category"].isin(ALLOWED_CATEGORIES)
    & (df["Quantity"] > 0)
    & (df["UnitPrice"] > 0)
    & (~df["is_cancellation"].fillna(True))
    & df["CustomerID"].notna()
    & df["InvoiceNo"].notna()
    & df["InvoiceNo"].ne("")
    & df["StockCode"].notna()
    & df["StockCode"].ne("")
)

eligible = df.loc[eligible_mask].copy()

print(f"Eligible sales rows: {len(eligible):,}")


# ============================================================
# TEMPORAL TRAIN-TEST SPLIT
# ============================================================

print_section("[3] TEMPORAL SPLIT")

eligible = eligible.sort_values(
    "InvoiceDate"
)

train = eligible[
    eligible["InvoiceDate"] < CUTOFF_DATE
].copy()

test = eligible[
    eligible["InvoiceDate"] >= CUTOFF_DATE
].copy()

train_invoice_count = train["InvoiceNo"].nunique()
test_invoice_count = test["InvoiceNo"].nunique()

print(f"Cutoff date       : {CUTOFF_DATE}")
print(f"Training rows     : {len(train):,}")
print(f"Testing rows      : {len(test):,}")
print(f"Training invoices : {train_invoice_count:,}")
print(f"Testing invoices  : {test_invoice_count:,}")

if train_invoice_count == 0 or test_invoice_count == 0:
    raise ValueError(
        "Temporal split produced an empty dataset."
    )


# ============================================================
# BUILD TRAINING BASKETS
# ============================================================

print_section("[4] BUILDING TRAINING BASKETS")

# A basket contains each distinct StockCode only once.
# Quantity is not used as repeated item frequency.

train_baskets = (
    train.groupby("InvoiceNo")["StockCode"]
    .apply(lambda values: sorted(set(values)))
)

train_baskets = [
    basket
    for basket in train_baskets
    if len(basket) > 1
]

print(f"Training baskets: {len(train_baskets):,}")

if not train_baskets:
    raise ValueError(
        "No multi-product training baskets found."
    )


# ============================================================
# BUILD DESCRIPTION LOOKUP
# ============================================================

print_section("[5] BUILDING PRODUCT DESCRIPTION LOOKUP")

description_lookup = (
    train.dropna(subset=["StockCode"])
    .groupby("StockCode")["Description"]
    .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown")
    .to_dict()
)

print(f"Products in lookup: {len(description_lookup):,}")


# ============================================================
# TRANSACTION ENCODING
# ============================================================

print_section("[6] TRANSACTION ENCODING")

encoder = TransactionEncoder()

encoded_array = encoder.fit(
    train_baskets
).transform(
    train_baskets,
    sparse=True,
)

basket_matrix = pd.DataFrame.sparse.from_spmatrix(
    encoded_array,
    index=range(len(train_baskets)),
    columns=encoder.columns_,
)

print(f"Basket matrix shape: {basket_matrix.shape}")
print(f"Unique products    : {len(encoder.columns_):,}")
print(f"Number of baskets  : {len(train_baskets):,}")


# ============================================================
# RUN FP-GROWTH EXPERIMENTS
# ============================================================

print_section("[7] RUNNING FP-GROWTH")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

experiment_summaries = []

for min_support in MIN_SUPPORTS:

    experiment_name = (
        f"support_{str(min_support).replace('.', '_')}"
    )

    experiment_dir = OUTPUT_DIR / experiment_name

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "-" * 60)
    print(f"EXPERIMENT: {experiment_name}")
    print(f"Minimum support   : {min_support}")
    print(f"Minimum confidence: {MIN_CONFIDENCE}")
    print("-" * 60)

    # --------------------------------------------------------
    # FREQUENT ITEMSETS
    # --------------------------------------------------------

    frequent_itemsets = fpgrowth(
        basket_matrix,
        min_support=min_support,
        use_colnames=True,
        max_len=3,
    )

    frequent_itemsets["itemset_size"] = (
        frequent_itemsets["itemsets"].apply(len)
    )

    frequent_itemsets["itemset_description"] = (
        frequent_itemsets["itemsets"].apply(
            lambda itemset: format_itemset(
                itemset,
                description_lookup,
            )
        )
    )

    print(
        f"Frequent itemsets: {len(frequent_itemsets):,}"
    )

    print("\nItemset size distribution:")

    print(
        frequent_itemsets["itemset_size"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # ASSOCIATION RULES
    # --------------------------------------------------------

    if len(frequent_itemsets) >= 2:

        try:
            rules = association_rules(
                frequent_itemsets,
                metric="confidence",
                min_threshold=MIN_CONFIDENCE,
                num_itemsets=len(train_baskets),
            )

        except TypeError:
            # Compatibility with older mlxtend versions.
            rules = association_rules(
                frequent_itemsets,
                metric="confidence",
                min_threshold=MIN_CONFIDENCE,
            )

    else:
        rules = pd.DataFrame()

    print(f"\nAssociation rules: {len(rules):,}")

    # --------------------------------------------------------
    # FORMAT RULES
    # --------------------------------------------------------

    if not rules.empty:

        rules["antecedents_description"] = (
            rules["antecedents"].apply(
                lambda itemset: format_itemset(
                    itemset,
                    description_lookup,
                )
            )
        )

        rules["consequents_description"] = (
            rules["consequents"].apply(
                lambda itemset: format_itemset(
                    itemset,
                    description_lookup,
                )
            )
        )

        rules = rules.sort_values(
            ["lift", "confidence", "support"],
            ascending=False,
        )

        print("\nTop 20 rules by lift:")

        display_columns = [
            "antecedents_description",
            "consequents_description",
            "support",
            "confidence",
            "lift",
        ]

        print(
            rules[display_columns]
            .head(20)
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # SAVE ITEMSETS
    # --------------------------------------------------------

    itemsets_export = frequent_itemsets.copy()

    itemsets_export["itemsets"] = (
        itemsets_export["itemsets"].apply(
            lambda values: " | ".join(sorted(values))
        )
    )

    itemsets_export.to_csv(
        experiment_dir / "frequent_itemsets.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SAVE RULES
    # --------------------------------------------------------

    if not rules.empty:

        rules_export = rules.copy()

        rules_export["antecedents"] = (
            rules_export["antecedents"].apply(
                lambda values: " | ".join(sorted(values))
            )
        )

        rules_export["consequents"] = (
            rules_export["consequents"].apply(
                lambda values: " | ".join(sorted(values))
            )
        )

        rules_export.to_csv(
            experiment_dir / "association_rules.csv",
            index=False,
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    rule_summary = calculate_rule_summary(rules)

    experiment_summaries.append({
        "experiment": experiment_name,
        "min_support": min_support,
        "min_confidence": MIN_CONFIDENCE,
        "training_invoices": len(train_baskets),
        "frequent_itemsets": len(frequent_itemsets),
        "single_itemsets": int(
            (frequent_itemsets["itemset_size"] == 1).sum()
        ),
        "two_itemsets": int(
            (frequent_itemsets["itemset_size"] == 2).sum()
        ),
        "three_itemsets": int(
            (frequent_itemsets["itemset_size"] == 3).sum()
        ),
        **rule_summary,
    })


# ============================================================
# EXPERIMENT COMPARISON
# ============================================================

print_section("[8] EXPERIMENT COMPARISON")

summary_df = pd.DataFrame(
    experiment_summaries
)

print(
    summary_df.to_string(index=False)
)

summary_df.to_csv(
    OUTPUT_DIR / "experiment_comparison.csv",
    index=False,
)


# ============================================================
# SAVE SPLIT INFORMATION
# ============================================================

split_summary = pd.DataFrame([
    {
        "cutoff_date": CUTOFF_DATE,
        "training_rows": len(train),
        "testing_rows": len(test),
        "training_invoices": train_invoice_count,
        "testing_invoices": test_invoice_count,
        "training_baskets": len(train_baskets),
        "training_products": train["StockCode"].nunique(),
        "testing_products": test["StockCode"].nunique(),
    }
])

split_summary.to_csv(
    OUTPUT_DIR / "temporal_split_summary.csv",
    index=False,
)


# ============================================================
# COMPLETION
# ============================================================

print_section("[9] FP-GROWTH EXPERIMENT COMPLETED")

print(f"Output directory: {OUTPUT_DIR}")
