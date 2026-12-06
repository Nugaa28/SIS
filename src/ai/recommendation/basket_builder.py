
import pandas as pd


def build_baskets(df):
    """
    Convert transaction rows into invoice-level product baskets.

    Returns:
        dict: {
            invoice_id: [product_1, product_2, ...]
        }
    """

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "InvoiceDate",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    baskets = (
        df.groupby("InvoiceNo")["StockCode"]
        .apply(
            lambda products: sorted(
                set(products.astype(str))
            )
        )
        .to_dict()
    )

    return baskets


def split_baskets_temporally(df, cutoff):
    """
    Split invoices into training and testing based on
    the earliest InvoiceDate of each invoice.

    Training: InvoiceDate < cutoff
    Testing: InvoiceDate >= cutoff
    """

    required_columns = [
        "InvoiceNo",
        "InvoiceDate",
        "StockCode",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    invoice_dates = (
        df.groupby("InvoiceNo")["InvoiceDate"]
        .min()
    )

    cutoff = pd.Timestamp(cutoff)

    train_invoices = invoice_dates[
        invoice_dates < cutoff
    ].index

    test_invoices = invoice_dates[
        invoice_dates >= cutoff
    ].index

    train_df = df[
        df["InvoiceNo"].isin(train_invoices)
    ].copy()

    test_df = df[
        df["InvoiceNo"].isin(test_invoices)
    ].copy()

    train_baskets = build_baskets(train_df)
    test_baskets = build_baskets(test_df)

    return train_baskets, test_baskets


def filter_multi_product_baskets(baskets):
    """
    Keep only baskets containing at least two distinct products.
    """

    return {
        invoice: products
        for invoice, products in baskets.items()
        if len(products) >= 2
    }
