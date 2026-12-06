
# ==============================================
# SIS BUSINESS CLASSIFICATION V3
# ==============================================

import pandas as pd


EXTREME_QUANTITY_THRESHOLD = 1000


def classify_business_categories(data):
    """
    Classify transaction records into business categories
    and evaluate record quality independently.

    Business classification:
        Identifies the business role of each StockCode.

    Record quality:
        Identifies missing descriptions, zero prices,
        negative quantities, and extreme quantities.

    Original DataFrame remains unchanged.
    """

    print("[INFO] Starting Business Classification V3...")

    # ==========================================
    # 1. VALIDATION
    # ==========================================

    required_columns = [
        "StockCode",
        "Description",
        "Quantity",
        "UnitPrice",
        "stockcode_category"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    result = data.copy()

    print("[INFO] Input validation completed.")

    # ==========================================
    # 2. NORMALIZATION
    # ==========================================

    codes = (
        result["StockCode"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    descriptions = (
        result["Description"]
        .astype("string")
        .str.strip()
    )

    desc_lower = descriptions.str.lower()

    quantity = pd.to_numeric(
        result["Quantity"],
        errors="coerce"
    )

    unit_price = pd.to_numeric(
        result["UnitPrice"],
        errors="coerce"
    )

    # ==========================================
    # 3. BUSINESS CLASSIFICATION
    # ==========================================

    result["business_category"] = "unverified"

    # Regular products
    regular_mask = result["stockcode_category"].isin([
        "numeric_product",
        "alphanumeric_product"
    ])

    result.loc[
        regular_mask,
        "business_category"
    ] = "regular_product"

    # Special business categories
    categories = {

        "shipping": [
            "POST",
            "DOT",
            "C2"
        ],

        "manual_adjustment": [
            "M",
            "ADJUST",
            "ADJUST2"
        ],

        "financial_adjustment": [
            "B",
            "BANK CHARGES",
            "AMAZONFEE",
            "CRUK"
        ],

        "discount": [
            "D"
        ],

        "sample": [
            "S"
        ]
    }

    for category, code_list in categories.items():

        mask = codes.isin(code_list)

        result.loc[
            mask,
            "business_category"
        ] = category

    # ==========================================
    # 4. VOUCHER CLASSIFICATION
    # ==========================================

    voucher_mask = codes.str.startswith(
        "GIFT_0001_",
        na=False
    )

    result.loc[
        voucher_mask,
        "business_category"
    ] = "voucher"

    # ==========================================
    # 5. SPECIAL PRODUCT CLASSIFICATION
    # ==========================================

    special_product_codes = [

        "DCGSSGIRL",
        "DCGSSBOY",
        "DCGS0003",
        "DCGS0070",
        "DCGS0076",
        "DCGS0069",
        "DCGS0004",
        "DCGS0058",
        "DCGS0066N",
        "DCGS0072",

        # Identified through investigation
        "DCGS0068",
        "DCGS0037",
        "DCGS0044",
        "DCGS0041",
        "DCGS0075",
        "DCGS0062",

        # Product-like codes
        "SP1002",
        "PADS"
    ]

    result.loc[
        codes.isin(special_product_codes),
        "business_category"
    ] = "special_product"

    # ==========================================
    # 6. TEST RECORD CLASSIFICATION
    # ==========================================

    test_codes = [
        "TEST001",
        "TEST002"
    ]

    test_mask = (
        codes.isin(test_codes)
        | desc_lower.str.contains(
            "this is a test product",
            na=False
        )
    )

    result.loc[
        test_mask,
        "business_category"
    ] = "test_record"

    print("[INFO] Business classification completed.")

    # ==========================================
    # 7. RECORD QUALITY FLAGS
    # ==========================================

    result["is_missing_description"] = (
        descriptions.isna()
        | desc_lower.eq("").fillna(False)
    )

    result["is_zero_price"] = (
        unit_price.eq(0).fillna(False)
    )

    result["is_negative_quantity"] = (
        quantity.lt(0).fillna(False)
    )

    result["is_extreme_quantity"] = (
        quantity.abs()
        .ge(EXTREME_QUANTITY_THRESHOLD)
        .fillna(False)
    )

    # ==========================================
    # 8. QUALITY FLAGS
    # Vectorized implementation
    # ==========================================

    flags = pd.Series(
        "",
        index=result.index,
        dtype="string"
    )

    quality_conditions = [
        (
            result["is_missing_description"],
            "missing_description"
        ),
        (
            result["is_zero_price"],
            "zero_price"
        ),
        (
            result["is_negative_quantity"],
            "negative_quantity"
        ),
        (
            result["is_extreme_quantity"],
            "extreme_quantity"
        )
    ]

    for condition, flag in quality_conditions:

        flags = flags + condition.map({
            True: flag + "|",
            False: ""
        })

    result["quality_flags"] = (
        flags
        .str.rstrip("|")
        .replace("", "none")
    )

    # ==========================================
    # 9. RECORD QUALITY STATUS
    # ==========================================

    result["record_quality"] = "normal"

    review_note = (
        result["is_zero_price"]
        | result["is_negative_quantity"]
    )

    review_required = (
        result["is_missing_description"]
        | result["is_extreme_quantity"]
    )

    result.loc[
        review_note,
        "record_quality"
    ] = "review_note"

    result.loc[
        review_required,
        "record_quality"
    ] = "review_required"

    print("[INFO] Record quality assessment completed.")

    return result


# ==============================================
# 10. BUSINESS CLASSIFICATION REPORT
# ==============================================

def print_business_category_report(data):

    required_columns = [
        "business_category",
        "record_quality",
        "StockCode"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing report columns: {missing}"
        )

    print("\n" + "=" * 60)
    print("       SIS BUSINESS CLASSIFICATION V3")
    print("=" * 60)

    # ------------------------------------------
    # Business category distribution
    # ------------------------------------------

    print("\n[1] BUSINESS CATEGORY DISTRIBUTION")

    print(
        data["business_category"]
        .value_counts()
        .to_string()
    )

    # ------------------------------------------
    # Category summary
    # ------------------------------------------

    print("\n[2] BUSINESS CATEGORY SUMMARY")

    summary = (
        data.groupby("business_category")
        .agg(
            rows=("StockCode", "size"),
            unique_codes=("StockCode", "nunique")
        )
        .sort_values(
            "rows",
            ascending=False
        )
    )

    print(summary.to_string())

    # ------------------------------------------
    # Record quality distribution
    # ------------------------------------------

    print("\n[3] RECORD QUALITY DISTRIBUTION")

    print(
        data["record_quality"]
        .value_counts()
        .to_string()
    )

    # ------------------------------------------
    # Quality flags
    # ------------------------------------------

    print("\n[4] DATA QUALITY FLAGS")

    quality_columns = [
        "is_missing_description",
        "is_zero_price",
        "is_negative_quantity",
        "is_extreme_quantity"
    ]

    quality_summary = (
        data[quality_columns]
        .sum()
        .astype(int)
    )

    print(quality_summary.to_string())

    # ------------------------------------------
    # Unverified records
    # ------------------------------------------

    print("\n[5] UNVERIFIED BUSINESS CATEGORIES")

    unverified = data[
        data["business_category"] == "unverified"
    ]

    print("Unverified rows:", len(unverified))

    print(
        "Unverified codes:",
        unverified["StockCode"].nunique()
    )

    # ------------------------------------------
    # Extreme quantity records
    # ------------------------------------------

    print("\n[6] EXTREME QUANTITY RECORDS")

    extreme = data[
        data["is_extreme_quantity"]
    ]

    if not extreme.empty:

        columns = [
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "UnitPrice",
            "business_category",
            "record_quality"
        ]

        print(
            extreme[columns].to_string(index=False)
        )

    else:
        print("No extreme quantity records found.")

    print("\n" + "=" * 60)
