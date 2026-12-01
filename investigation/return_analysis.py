
def analyze_return_patterns(data):
    """
    Investigate negative quantities and cancellation patterns.
    Expects preprocessed transaction data.
    """

    required_columns = [
        "Quantity",
        "is_cancellation",
        "InvoiceNo",
        "_sis_revenue"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("\n" + "=" * 55)
    print("       SIS RETURN PATTERN ANALYSIS")
    print("=" * 55)

    negative = data[data["Quantity"] < 0].copy()

    cancellation_negative = negative[
        negative["is_cancellation"]
    ]

    return_negative = negative[
        ~negative["is_cancellation"]
    ]

    print("\n[1] NEGATIVE QUANTITY CLASSIFICATION")
    print(f"Total negative rows: {len(negative):,}")

    print(
        f"Cancellation invoices: "
        f"{len(cancellation_negative):,}"
    )

    print(
        f"Non-cancellation negative rows: "
        f"{len(return_negative):,}"
    )

    print("\n[2] NEGATIVE VALUE ANALYSIS")

    print(
        f"Cancellation value: "
        f"{cancellation_negative['_sis_revenue'].abs().sum():,.2f}"
    )

    print(
        f"Non-cancellation return value: "
        f"{return_negative['_sis_revenue'].abs().sum():,.2f}"
    )

    print("\n[3] INVOICE PREFIX ANALYSIS")

    prefix_counts = (
        data["InvoiceNo"]
        .astype("string")
        .str.startswith("C", na=False)
        .value_counts()
    )

    print(prefix_counts)

    print("\n[4] RETURN PATTERN SUMMARY")

    result = {
        "negative_quantity_rows": len(negative),
        "cancellation_negative_rows": len(cancellation_negative),
        "return_negative_rows": len(return_negative),
        "cancellation_negative_value": float(
            cancellation_negative["_sis_revenue"].abs().sum()
        ),
        "return_negative_value": float(
            return_negative["_sis_revenue"].abs().sum()
        )
    }

    print("\n" + "=" * 55)

    return result
