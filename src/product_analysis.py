
import pandas as pd


def analyze_products(
    df,
    product_col="StockCode",
    description_col="Description",
    quantity_col="Quantity",
    price_col="UnitPrice",
    category_col="business_category",
    top_n=10
):
    """
    Analyze product sales performance.

    Only regular_product and special_product categories
    are included in the sales analysis.

    Sales metrics include positive quantities from
    non-cancellation transactions.
    """

    print("\n" + "=" * 55)
    print("            SIS PRODUCT ANALYSIS")
    print("=" * 55)

    results = {}

    # 1. Validate required columns
    required_columns = [
        product_col,
        quantity_col,
        price_col,
        category_col
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print("Missing required columns:", missing_columns)
        return results

    # 2. Filter business categories
    product_categories = [
        "regular_product",
        "special_product"
    ]

    analysis_df = df[
        df[category_col].isin(product_categories)
    ].copy()

    # Normalize numeric columns
    analysis_df[quantity_col] = pd.to_numeric(
        analysis_df[quantity_col],
        errors="coerce"
    )

    analysis_df[price_col] = pd.to_numeric(
        analysis_df[price_col],
        errors="coerce"
    )

    # Identify cancellation records
    if "is_cancellation" in analysis_df.columns:
        cancellation = (
            analysis_df["is_cancellation"]
            .fillna(False)
            .astype(bool)
        )
    else:
        cancellation = (
            analysis_df["InvoiceNo"]
            .astype("string")
            .str.startswith("C", na=False)
        )

    # 3. Define positive sales records
    sales_df = analysis_df[
        (analysis_df[quantity_col] > 0)
        & (~cancellation)
        & (analysis_df[price_col] > 0)
        & analysis_df[product_col].notna()
    ].copy()

    sales_df["_sis_product_revenue"] = (
        sales_df[quantity_col] * sales_df[price_col]
    )

    # 4. Product diversity
    print("\n[1] PRODUCT DIVERSITY")

    unique_products = sales_df[product_col].nunique()

    print(f"Unique products: {unique_products:,}")

    results["unique_products"] = int(unique_products)
    results["eligible_sales_rows"] = int(len(sales_df))

    # 5. Sales volume
    print("\n[2] PRODUCT SALES VOLUME")

    product_quantity = (
        sales_df.groupby(product_col)[quantity_col]
        .sum()
        .sort_values(ascending=False)
    )

    print(product_quantity.head(top_n))

    results["top_products_by_quantity"] = (
        product_quantity.head(top_n).to_dict()
    )

    # 6. Product revenue
    print("\n[3] PRODUCT REVENUE")

    product_revenue = (
        sales_df.groupby(product_col)["_sis_product_revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    print(product_revenue.head(top_n))

    total_revenue = product_revenue.sum()

    results["total_product_revenue"] = float(total_revenue)

    results["top_products_by_revenue"] = (
        product_revenue.head(top_n).to_dict()
    )

    # 7. Product descriptions
    if description_col in sales_df.columns:

        descriptions = (
            sales_df.groupby(product_col)[description_col]
            .agg(
                lambda values: (
                    values.dropna().mode().iloc[0]
                    if not values.dropna().mode().empty
                    else None
                )
            )
        )

        results["product_descriptions"] = descriptions.to_dict()

    # 8. Revenue concentration
    print("\n[4] REVENUE CONCENTRATION")

    if total_revenue > 0:

        top_share = (
            product_revenue.head(top_n).sum()
            / total_revenue
        ) * 100

        print(
            f"Top {top_n} products revenue share: "
            f"{top_share:.2f}%"
        )

        results["top_n_revenue_share"] = round(
            float(top_share), 2
        )

    print("\n" + "=" * 55)

    return results
