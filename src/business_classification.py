
def classify_business_categories(data):

    required_columns = [
        "StockCode",
        "Description",
        "stockcode_category"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    result = data.copy()

    codes = result["StockCode"].astype("string").str.strip()
    descriptions = result["Description"].astype("string").str.strip()
    desc_lower = descriptions.str.lower()

    result["business_category"] = "unverified"

    # Regular products
    result.loc[
        result["stockcode_category"].isin([
            "numeric_product",
            "alphanumeric_product"
        ]),
        "business_category"
    ] = "regular_product"

    # Business categories based on known StockCodes
    categories = {
        "shipping": ["POST", "DOT", "C2"],
        "manual_adjustment": ["M", "m"],
        "financial_adjustment": [
            "B", "BANK CHARGES", "AMAZONFEE", "CRUK"
        ],
        "discount": ["D"],
        "sample": ["S"]
    }

    for category, code_list in categories.items():
        result.loc[
            codes.isin(code_list),
            "business_category"
        ] = category

    # Vouchers
    result.loc[
        codes.str.startswith("gift_0001_", na=False),
        "business_category"
    ] = "voucher"

    # Special products
    special_product_codes = [
        "DCGSSGIRL",
        "DCGSSBOY",
        "DCGS0003",
        "DCGS0070",
        "DCGS0076",
        "DCGS0069",
        "DCGS0004",
        "PADS"
    ]

    valid_description = (
        descriptions.notna()
        & desc_lower.ne("")
        & desc_lower.ne("ebay")
    )

    result.loc[
        codes.isin(special_product_codes) & valid_description,
        "business_category"
    ] = "special_product"

    print("\nBUSINESS CATEGORY DISTRIBUTION")
    print(result["business_category"].value_counts())

    print("\nBUSINESS CATEGORY SUMMARY")

    print(
        result.groupby("business_category")
        .agg(
            rows=("StockCode", "size"),
            unique_codes=("StockCode", "nunique")
        )
        .sort_values("rows", ascending=False)
    )

    return result
