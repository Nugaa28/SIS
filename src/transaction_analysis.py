
import pandas as pd


PRODUCT_CATEGORIES = [
    "regular_product",
    "special_product"
]


def analyze_transactions(df):
    """
    SIS Transaction Analysis V2

    Separates product sales, cancellations, returns,
    discounts, shipping, and business adjustments.
    """

    required_columns = [
        "InvoiceNo",
        "Quantity",
        "UnitPrice",
        "business_category"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df.copy()

    # --------------------------------------------------
    # 1. NORMALIZE TRANSACTION VALUES
    # --------------------------------------------------

    quantity = pd.to_numeric(
        data["Quantity"],
        errors="coerce"
    ).fillna(0)

    price = pd.to_numeric(
        data["UnitPrice"],
        errors="coerce"
    ).fillna(0)

    if "_sis_revenue" in data.columns:
        line_value = pd.to_numeric(
            data["_sis_revenue"],
            errors="coerce"
        ).fillna(0)
    else:
        line_value = quantity * price

    category = (
        data["business_category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------
    # 2. CLASSIFY TRANSACTION TYPES
    # --------------------------------------------------

    if "is_cancellation" in data.columns:
        cancellation = (
            data["is_cancellation"]
            .fillna(False)
            .astype(bool)
        )
    else:
        cancellation = (
            data["InvoiceNo"]
            .astype("string")
            .str.upper()
            .str.startswith("C", na=False)
        )

    is_product = category.isin(PRODUCT_CATEGORIES)

    positive_quantity = quantity > 0
    negative_quantity = quantity < 0

    product_sales = (
        is_product
        & positive_quantity
        & ~cancellation
        & (price > 0)
    )

    product_cancellations = (
        is_product
        & cancellation
    )

    product_returns = (
        is_product
        & negative_quantity
        & ~cancellation
    )

    discount = category.eq("discount")
    shipping = category.eq("shipping")
    financial = category.eq("financial_adjustment")
    manual = category.eq("manual_adjustment")
    sample = category.eq("sample")
    voucher = category.eq("voucher")
    test = category.eq("test_record")
    unverified = category.eq("unverified")

    # --------------------------------------------------
    # 3. CALCULATE FINANCIAL METRICS
    # --------------------------------------------------

    gross_product_sales = line_value[
        product_sales
    ].clip(lower=0).sum()

    cancellation_value = line_value[
        product_cancellations
    ].abs().sum()

    return_value = line_value[
        product_returns
    ].abs().sum()

    discount_value = line_value[
        discount
    ].abs().sum()

    shipping_value = line_value[
        shipping
    ].sum()

    financial_adjustment_value = line_value[
        financial
    ].sum()

    manual_adjustment_value = line_value[
        manual
    ].sum()

    net_product_revenue = (
        gross_product_sales
        - cancellation_value
        - return_value
    )

    # --------------------------------------------------
    # 4. TRANSACTION COUNTS
    # --------------------------------------------------

    total_invoices = data["InvoiceNo"].nunique()

    cancellation_invoices = (
        data.loc[cancellation, "InvoiceNo"].nunique()
    )

    sales_invoices = (
        data.loc[~cancellation, "InvoiceNo"].nunique()
    )

    # --------------------------------------------------
    # 5. QUANTITY ANALYSIS
    # --------------------------------------------------

    quantity_summary = {
        "positive_quantity_lines": int(
            positive_quantity.sum()
        ),
        "negative_quantity_lines": int(
            negative_quantity.sum()
        ),
        "cancellation_lines": int(
            cancellation.sum()
        ),
        "non_cancellation_negative_lines": int(
            (negative_quantity & ~cancellation).sum()
        )
    }

    # --------------------------------------------------
    # 6. BUSINESS CATEGORY SUMMARY
    # --------------------------------------------------

    data["_analysis_value"] = line_value
    data["_analysis_quantity"] = quantity

    category_summary = (
        data.groupby(
            "business_category",
            dropna=False
        )
        .agg(
            line_count=("_analysis_value", "size"),
            total_quantity=("_analysis_quantity", "sum"),
            total_line_value=("_analysis_value", "sum"),
            positive_value=(
                "_analysis_value",
                lambda x: x[x > 0].sum()
            ),
            negative_value=(
                "_analysis_value",
                lambda x: x[x < 0].sum()
            )
        )
        .sort_values(
            "line_count",
            ascending=False
        )
    )

    # --------------------------------------------------
    # 7. BUILD RESULTS
    # --------------------------------------------------

    results = {
        "transaction_count": {
            "total_invoices": int(total_invoices),
            "sales_invoices": int(sales_invoices),
            "cancellation_invoices": int(
                cancellation_invoices
            )
        },

        "quantity_summary": quantity_summary,

        "financial_summary": {
            "gross_product_sales": float(
                gross_product_sales
            ),
            "cancellation_value": float(
                cancellation_value
            ),
            "return_value": float(return_value),
            "net_product_revenue": float(
                net_product_revenue
            ),
            "discount_value": float(discount_value),
            "shipping_value": float(shipping_value),
            "financial_adjustment_value": float(
                financial_adjustment_value
            ),
            "manual_adjustment_value": float(
                manual_adjustment_value
            )
        },

        "record_summary": {
            "sample_lines": int(sample.sum()),
            "voucher_lines": int(voucher.sum()),
            "test_lines": int(test.sum()),
            "unverified_lines": int(unverified.sum())
        },

        "business_category_summary": (
            category_summary.reset_index()
        )
    }

    # --------------------------------------------------
    # 8. PRINT REPORT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("          SIS TRANSACTION ANALYSIS V2")
    print("=" * 60)

    print("\n[1] TRANSACTION COUNT")

    for key, value in results["transaction_count"].items():
        print(f"{key:30}: {value:,}")

    print("\n[2] QUANTITY SUMMARY")

    for key, value in quantity_summary.items():
        print(f"{key:35}: {value:,}")

    print("\n[3] PRODUCT FINANCIAL SUMMARY")

    for key, value in results["financial_summary"].items():
        print(f"{key:35}: {value:,.2f}")

    print("\n[4] OTHER RECORD CATEGORIES")

    for key, value in results["record_summary"].items():
        print(f"{key:30}: {value:,}")

    print("\n[5] BUSINESS CATEGORY SUMMARY")

    print(category_summary.to_string())

    print("\n" + "=" * 60)
    print("TRANSACTION ANALYSIS V2 COMPLETED")
    print("=" * 60)

    return results
