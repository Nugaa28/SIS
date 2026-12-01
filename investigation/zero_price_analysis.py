
def analyze_zero_price_patterns(data):
    """
    Investigate transactions with zero unit price.
    Expects preprocessed transaction data.
    """

    required_columns = [
        "UnitPrice",
        "Quantity",
        "is_cancellation",
        "StockCode",
        "InvoiceNo",
        "Description"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    zero_price = data[data["UnitPrice"] == 0].copy()

    positive_zero = zero_price[zero_price["Quantity"] > 0]
    negative_zero = zero_price[zero_price["Quantity"] < 0]

    print("\n" + "=" * 55)
    print("       SIS ZERO PRICE INVESTIGATION")
    print("=" * 55)

    print("\n[1] ZERO PRICE SUMMARY")
    print(f"Total zero-price rows : {len(zero_price):,}")
    print(f"Positive quantity     : {len(positive_zero):,}")
    print(f"Negative quantity     : {len(negative_zero):,}")

    print("\n[2] ZERO PRICE BY INVOICE TYPE")
    print(zero_price["is_cancellation"].value_counts(dropna=False))

    print("\n[3] TOP ZERO-PRICE PRODUCTS")
    print(zero_price["StockCode"].value_counts().head(15))

    print("\n[4] SAMPLE POSITIVE ZERO-PRICE TRANSACTIONS")
    print(
        positive_zero[
            ["InvoiceNo", "StockCode", "Description",
             "Quantity", "UnitPrice"]
        ].head(15).to_string(index=False)
    )

    print("\n" + "=" * 55)


def investigate_zero_price_context(data):
    """
    Investigate contextual characteristics of zero-price transactions.
    """

    required_columns = [
        "UnitPrice",
        "Description",
        "CustomerID",
        "Country",
        "InvoiceNo",
        "StockCode",
        "Quantity"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    zero = data[data["UnitPrice"] == 0].copy()

    print("\n" + "=" * 55)
    print("       SIS ZERO PRICE CONTEXT ANALYSIS")
    print("=" * 55)

    print("\n[1] MISSING DESCRIPTION")
    print(f"Missing description: {zero['Description'].isna().sum():,}")

    print("\n[2] CUSTOMER ID")
    print(f"Missing CustomerID: {zero['CustomerID'].isna().sum():,}")

    print("\n[3] DESCRIPTION DISTRIBUTION")
    print(
        zero["Description"]
        .fillna("[MISSING]")
        .value_counts()
        .head(15)
    )

    print("\n[4] COUNTRY DISTRIBUTION")
    print(zero["Country"].value_counts().head(15))

    print("\n[5] MOST FREQUENT INVOICES")
    print(
        zero.groupby("InvoiceNo")
        .agg(
            line_count=("StockCode", "size"),
            total_quantity=("Quantity", "sum"),
            product_count=("StockCode", "nunique")
        )
        .sort_values("line_count", ascending=False)
        .head(15)
    )

    print("\n[6] ZERO PRICE BY QUANTITY TYPE")
    print(
        zero.assign(
            quantity_type=zero["Quantity"].apply(
                lambda x: (
                    "Positive" if x > 0
                    else "Negative" if x < 0
                    else "Zero"
                )
            )
        )["quantity_type"].value_counts()
    )

    print("\n" + "=" * 55)


def analyze_zero_price_invoices(data):
    """
    Analyze invoice composition for invoices containing zero-price records.
    Expects preprocessed transaction data.
    """

    required_columns = [
        "UnitPrice",
        "InvoiceNo",
        "StockCode",
        "Quantity",
        "_sis_revenue",
        "CustomerID",
        "Description"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    zero = data[data["UnitPrice"] == 0].copy()

    zero_invoice_ids = zero["InvoiceNo"].unique()

    invoice_data = data[
        data["InvoiceNo"].isin(zero_invoice_ids)
    ].copy()

    invoice_summary = (
        invoice_data.groupby("InvoiceNo")
        .agg(
            total_lines=("StockCode", "size"),
            zero_price_lines=(
                "UnitPrice",
                lambda x: (x == 0).sum()
            ),
            normal_price_lines=(
                "UnitPrice",
                lambda x: (x > 0).sum()
            ),
            total_quantity=("Quantity", "sum"),
            total_revenue=("_sis_revenue", "sum"),
            customer_id=("CustomerID", "first")
        )
    )

    print("\n" + "=" * 55)
    print("       SIS ZERO PRICE INVOICE ANALYSIS")
    print("=" * 55)

    print("\n[1] INVOICE COMPOSITION")

    print(
        f"Invoices containing zero price: "
        f"{len(invoice_summary):,}"
    )

    print(
        f"Invoices with mixed prices: "
        f"{((invoice_summary['zero_price_lines'] > 0) & (invoice_summary['normal_price_lines'] > 0)).sum():,}"
    )

    print(
        f"Invoices with zero-price only: "
        f"{(invoice_summary['normal_price_lines'] == 0).sum():,}"
    )

    print("\n[2] TOP INVOICES WITH ZERO-PRICE RECORDS")

    print(
        invoice_summary
        .sort_values("zero_price_lines", ascending=False)
        .head(15)
        .to_string()
    )

    print("\n[3] EXAMPLE: INVOICE 539856")

    example = data[data["InvoiceNo"] == "539856"]

    print(
        example[
            ["InvoiceNo", "StockCode", "Description",
             "Quantity", "UnitPrice", "_sis_revenue"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 55)

    return invoice_summary
