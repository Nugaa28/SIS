
import pandas as pd


def analyze_transactions(
    df,
    quantity_col=None,
    price_col=None,
    transaction_col=None
):
    """
    Analyze transaction characteristics.
    """

    print("\n" + "=" * 55)
    print("          SIS TRANSACTION ANALYSIS")
    print("=" * 55)

    results = {}

    # 1. Transaction count
    print("\n[1] TRANSACTION COUNT")

    if transaction_col and transaction_col in df.columns:
        transaction_count = df[transaction_col].nunique()
        print(f"Unique transactions: {transaction_count:,}")

        results["unique_transactions"] = int(transaction_count)
    else:
        print("Transaction identifier not specified.")

    # 2. Quantity analysis
    print("\n[2] QUANTITY ANALYSIS")

    if quantity_col and quantity_col in df.columns:

        quantity = pd.to_numeric(
            df[quantity_col],
            errors="coerce"
        )

        print(quantity.describe())

        results["quantity_mean"] = float(quantity.mean())
        results["quantity_median"] = float(quantity.median())

    else:
        print("Quantity column not specified.")

    # 3. Transaction value
    print("\n[3] TRANSACTION VALUE")

    if (
        quantity_col in df.columns
        and price_col in df.columns
        and quantity_col is not None
        and price_col is not None
    ):

        quantity = pd.to_numeric(
            df[quantity_col],
            errors="coerce"
        )

        price = pd.to_numeric(
            df[price_col],
            errors="coerce"
        )

        transaction_value = quantity * price

        print(transaction_value.describe())

        results["total_value"] = float(
            transaction_value.sum()
        )

        results["average_value"] = float(
            transaction_value.mean()
        )

    else:
        print("Quantity and price columns are required.")

    print("\n" + "=" * 55)

    return results
