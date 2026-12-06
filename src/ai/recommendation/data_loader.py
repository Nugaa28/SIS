
import pandas as pd

from .config import (
    DATA_PATH,
    ELIGIBLE_CATEGORIES,
)


REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "business_category",
]


def load_transactions():
    """
    Load processed transaction data and validate required columns.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
    )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce",
    )

    return df


def filter_eligible_transactions(df):
    """
    Apply the same eligibility rules used in recommendation experiments.
    """

    eligible = df.copy()

    eligible = eligible[
        eligible["business_category"].isin(
            ELIGIBLE_CATEGORIES
        )
    ]

    eligible = eligible[
        (eligible["Quantity"] > 0)
        & (eligible["UnitPrice"] > 0)
    ]

    eligible = eligible[
        eligible["CustomerID"].notna()
        & eligible["InvoiceNo"].notna()
        & eligible["StockCode"].notna()
    ]

    eligible = eligible[
        eligible["InvoiceNo"].astype(str).str.strip().ne("")
        & eligible["StockCode"].astype(str).str.strip().ne("")
    ]

    return eligible.copy()


def load_eligible_transactions():
    """
    Load dataset and return eligible recommendation transactions.
    """

    df = load_transactions()

    eligible = filter_eligible_transactions(df)

    return eligible
