
import pandas as pd

from mlxtend.frequent_patterns import (
    fpgrowth,
    association_rules,
)


def build_transaction_matrix(baskets):
    """
    Convert invoice baskets into a binary transaction matrix.
    Rows represent invoices and columns represent products.
    """

    if not baskets:
        raise ValueError("No baskets available.")

    records = [
        (invoice_id, product)
        for invoice_id, products in baskets.items()
        for product in products
    ]

    transaction_df = pd.DataFrame(
        records,
        columns=["InvoiceNo", "StockCode"],
    )

    transaction_df["value"] = 1

    matrix = transaction_df.pivot_table(
        index="InvoiceNo",
        columns="StockCode",
        values="value",
        fill_value=0,
        aggfunc="max",
    )

    return matrix.astype(bool)


def train_fpgrowth(
    transaction_matrix,
    min_support=0.005,
    max_len=3,
    min_confidence=0.20,
):
    """
    Train FP-Growth and generate association rules.
    """

    if transaction_matrix.empty:
        raise ValueError("Transaction matrix is empty.")

    frequent_itemsets = fpgrowth(
        transaction_matrix,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )

    if frequent_itemsets.empty:
        raise ValueError(
            "No frequent itemsets found. "
            "Consider lowering min_support."
        )

    try:
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
            num_itemsets=len(transaction_matrix),
        )
    except TypeError:
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )

    return frequent_itemsets, rules
