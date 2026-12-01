
def analyze_special_stock_codes(data):

    required_columns = [
        "StockCode",
        "Description",
        "Quantity",
        "UnitPrice",
        "_sis_revenue"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    known_special_codes = [
        "POST",
        "DOT",
        "M",
        "D",
        "S",
        "BANK CHARGES",
        "AMAZONFEE",
        "CRUK",
        "C2",
        "B",
        "m"
    ]

    special = data[
        data["StockCode"].astype("string").str.strip().isin(
            known_special_codes
        )
    ].copy()

    print("\nSPECIAL STOCKCODE SUMMARY")
    print("Total rows:", len(special))
    print("Unique codes:", special["StockCode"].nunique())

    summary = (
        special.groupby("StockCode")
        .agg(
            line_count=("StockCode", "count"),
            description=("Description", "first"),
            total_quantity=("Quantity", "sum"),
            total_revenue=("_sis_revenue", "sum"),
            avg_price=("UnitPrice", "mean")
        )
        .sort_values("line_count", ascending=False)
    )

    print("\nMOST FREQUENT SPECIAL CODES")
    print(summary)

    print("\nZERO PRICE SPECIAL CODES")
    print(
        special.loc[special["UnitPrice"] == 0, "StockCode"]
        .value_counts()
    )

    return special


def classify_stockcode_patterns(data):

    required_columns = [
        "StockCode",
        "Description",
        "Quantity",
        "UnitPrice",
        "_sis_revenue"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    codes = data["StockCode"].astype("string").str.strip()

    # Kode produk alfanumerik, misalnya 85123A
    alphanumeric = codes.str.fullmatch(
        r"\d+[A-Za-z]+",
        na=False
    )

    # Kode yang seluruhnya numerik
    numeric = codes.str.fullmatch(
        r"\d+",
        na=False
    )

    # Kode nonproduk yang sudah teridentifikasi
    known_special_codes = [
        "POST",
        "DOT",
        "M",
        "D",
        "CRUK",
        "BANK CHARGES",
        "AMAZONFEE",
        "S",
        "C2",
        "B",
        "m"
    ]

    known_special = codes.isin(known_special_codes)

    # Kode lain yang belum terklasifikasi
    other = ~(alphanumeric | numeric | known_special)

    classified = data.copy()

    classified["stockcode_category"] = "other"
    classified.loc[numeric, "stockcode_category"] = "numeric_product"
    classified.loc[alphanumeric, "stockcode_category"] = "alphanumeric_product"
    classified.loc[known_special, "stockcode_category"] = "known_special"

    print("\n" + "=" * 55)
    print("       SIS STOCKCODE CLASSIFICATION")
    print("=" * 55)

    print("\n[1] CATEGORY DISTRIBUTION")
    print(classified["stockcode_category"].value_counts())

    print("\n[2] KNOWN SPECIAL CODES")
    print(
        classified[classified["stockcode_category"] == "known_special"]
        .groupby("StockCode")
        .agg(
            rows=("StockCode", "size"),
            description=("Description", "first"),
            revenue=("_sis_revenue", "sum")
        )
        .sort_values("rows", ascending=False)
        .to_string()
    )

    print("\n[3] UNCLASSIFIED CODES")
    print(
        classified.loc[other, "StockCode"]
        .value_counts()
        .head(30)
    )

    print("\n[4] UNCLASSIFIED CODE DETAILS")
    print(
        classified.loc[other]
        .groupby("StockCode")
        .agg(
            rows=("StockCode", "size"),
            description=("Description", "first"),
            quantity=("Quantity", "sum"),
            revenue=("_sis_revenue", "sum"),
            avg_price=("UnitPrice", "mean")
        )
        .sort_values("rows", ascending=False)
        .to_string()
    )

    print("\n" + "=" * 55)

    return classified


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

    result.loc[
        result["stockcode_category"].isin([
            "numeric_product",
            "alphanumeric_product"
        ]),
        "business_category"
    ] = "regular_product"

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

    result.loc[
        codes.str.startswith("gift_0001_", na=False),
        "business_category"
    ] = "voucher"

    special_product_codes = [
        "DCGSSGIRL", "DCGSSBOY", "DCGS0003",
        "DCGS0070", "DCGS0076", "DCGS0069",
        "DCGS0004", "PADS"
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


def inspect_unknown_stockcodes(data):
    """
    Investigate StockCode entries that remain unclassified.
    Expects data with stockcode_category already assigned.
    """

    required_columns = [
        "StockCode",
        "stockcode_category",
        "Description",
        "Quantity",
        "UnitPrice",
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

    unknown = data[
        data["stockcode_category"] == "other"
    ].copy()

    print("\n" + "=" * 55)
    print("       SIS UNKNOWN STOCKCODE INVESTIGATION")
    print("=" * 55)

    summary = (
        unknown.groupby("StockCode")
        .agg(
            rows=("StockCode", "size"),
            descriptions=(
                "Description",
                lambda x: ", ".join(
                    x.dropna().astype(str).unique()[:5]
                )
            ),
            positive_qty=("Quantity", lambda x: (x > 0).sum()),
            negative_qty=("Quantity", lambda x: (x < 0).sum()),
            zero_price=("UnitPrice", lambda x: (x == 0).sum()),
            revenue=("_sis_revenue", "sum")
        )
        .sort_values("rows", ascending=False)
    )

    print("\n[1] UNKNOWN CODE PROFILE")
    print(summary.to_string())

    print("\n[2] SUMMARY")
    print(f"Unknown rows: {len(unknown):,}")
    print(f"Unique codes: {unknown['StockCode'].nunique():,}")
    print(
        f"Missing descriptions: "
        f"{unknown['Description'].isna().sum():,}"
    )

    print("\n" + "=" * 55)

    return summary
