
import pandas as pd


def analyze_products(
    df,
    product_col=None,
    quantity_col=None,
    revenue_col=None,
    price_col=None,
    top_n=10
):
    """
    Analyze product distribution and sales performance.
    """

    print("\n" + "=" * 55)
    print("            SIS PRODUCT ANALYSIS")
    print("=" * 55)

    results = {}

    # Validate product column
    if product_col not in df.columns:
        print("Product column not specified or not found.")
        return results

    # Prepare analysis data
    analysis_df = df.copy()

    # 1. Product diversity
    print("\n[1] PRODUCT DIVERSITY")

    unique_products = analysis_df[product_col].nunique()

    print(f"Unique products: {unique_products:,}")

    results["unique_products"] = int(unique_products)

    # 2. Quantity analysis
    print("\n[2] PRODUCT SALES VOLUME")

    if quantity_col and quantity_col in df.columns:

        analysis_df[quantity_col] = pd.to_numeric(
            analysis_df[quantity_col],
            errors="coerce"
        )

        product_quantity = (
            analysis_df
            .groupby(product_col)[quantity_col]
            .sum()
            .sort_values(ascending=False)
        )

        print(product_quantity.head(top_n))

        results["top_products_by_quantity"] = (
            product_quantity.head(top_n).to_dict()
        )

    else:
        print("Quantity column not specified.")

    # 3. Revenue analysis
    print("\n[3] PRODUCT REVENUE")

    if revenue_col and revenue_col in df.columns:

        analysis_df["_sis_revenue"] = pd.to_numeric(
            analysis_df[revenue_col],
            errors="coerce"
        )

    elif (
        quantity_col
        and quantity_col in df.columns
        and price_col
        and price_col in df.columns
    ):

        quantity = pd.to_numeric(
            analysis_df[quantity_col],
            errors="coerce"
        )

        price = pd.to_numeric(
            analysis_df[price_col],
            errors="coerce"
        )

        analysis_df["_sis_revenue"] = quantity * price

    else:
        analysis_df["_sis_revenue"] = None

    if analysis_df["_sis_revenue"].notna().any():

        product_revenue = (
            analysis_df
            .groupby(product_col)["_sis_revenue"]
            .sum()
            .sort_values(ascending=False)
        )

        print(product_revenue.head(top_n))

        total_revenue = product_revenue.sum()

        results["total_revenue"] = float(total_revenue)

        results["top_products_by_revenue"] = (
            product_revenue.head(top_n).to_dict()
        )

        # 4. Revenue concentration
        print("\n[4] REVENUE CONCENTRATION")

        if total_revenue != 0:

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

    else:
        print("Revenue information unavailable.")

    print("\n" + "=" * 55)

    return results
