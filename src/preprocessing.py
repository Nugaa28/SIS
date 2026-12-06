
import pandas as pd
import numpy as np


# =====================================================
# 1. CONFIGURATION
# =====================================================

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "Quantity",
    "InvoiceDate",
    "UnitPrice"
]

KNOWN_SPECIAL_CODES = [
    "POST",
    "DOT",
    "M",
    "D",
    "CRUK",
    "BANK CHARGES",
    "AMAZONFEE",
    "S"
]


# =====================================================
# 2. HELPER FUNCTIONS
# =====================================================

def validate_required_columns(df):
    """
    Validate required columns before preprocessing.
    """

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def normalize_customer_id(data):
    """
    Normalize CustomerID while preserving missing values.

    Integer-like IDs become nullable Int64.
    Non-numeric identifiers remain strings.
    """

    if "CustomerID" not in data.columns:
        return data

    original = data["CustomerID"]

    numeric = pd.to_numeric(
        original,
        errors="coerce"
    )

    non_missing = original.notna()

    numeric_values = numeric[non_missing]

    is_numeric = (
        numeric_values.notna().all()
        and np.isfinite(numeric_values).all()
    )

    is_integer = (
        is_numeric
        and np.isclose(
            numeric_values % 1,
            0
        ).all()
    )

    if is_integer:

        data["CustomerID"] = numeric.astype("Int64")

    else:

        data["CustomerID"] = (
            original.astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    return data


# =====================================================
# 3. DATA PREPROCESSING
# =====================================================

def preprocess_retail(df):
    """
    Prepare retail transaction data without modifying
    the original dataset.

    Main responsibilities:
    - Normalize data types.
    - Identify transaction categories.
    - Validate numeric values.
    - Calculate revenue metrics.
    - Calculate quantity metrics.
    """

    print("\n" + "=" * 55)
    print("       SIS DATA PREPROCESSING")
    print("=" * 55)

    # -------------------------------------------------
    # Copy original dataset
    # -------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    data = df.copy()

    validate_required_columns(data)

    # -------------------------------------------------
    # 1. Normalize data types
    # -------------------------------------------------

    data["InvoiceNo"] = (
        data["InvoiceNo"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"],
        errors="coerce"
    )

    data["Quantity"] = pd.to_numeric(
        data["Quantity"],
        errors="coerce"
    )

    data["UnitPrice"] = pd.to_numeric(
        data["UnitPrice"],
        errors="coerce"
    )

    data = normalize_customer_id(data)

    # -------------------------------------------------
    # 2. Validate numeric values
    # -------------------------------------------------

    valid_quantity = (
        data["Quantity"].notna()
        & np.isfinite(data["Quantity"])
    )

    valid_unit_price = (
        data["UnitPrice"].notna()
        & np.isfinite(data["UnitPrice"])
    )

    data["is_invalid_quantity"] = ~valid_quantity

    data["is_invalid_unit_price"] = ~valid_unit_price

    data["is_negative_unit_price"] = (
        valid_unit_price
        & (data["UnitPrice"] < 0)
    )

    # Numeric validity and business meaning are separate concerns.
    # Negative prices are numeric values, but are not ordinary sales prices.
    data["is_invalid_numeric"] = (
        ~valid_quantity
        | ~valid_unit_price
    )

    data["is_valid_numeric"] = ~data["is_invalid_numeric"]

    data["is_valid_for_revenue"] = (
        data["is_valid_numeric"]
        & ~data["is_negative_unit_price"]
    )

    # -------------------------------------------------
    # 3. Identify transaction categories
    # -------------------------------------------------

    # Invoice prefix identifies cancellation-related records.
    # Quantity determines whether a row has a cancellation impact.
    data["is_cancellation"] = (
        data["InvoiceNo"]
        .str.upper()
        .str.startswith("C", na=False)
    )

    data["is_cancellation_effective"] = (
        data["is_cancellation"]
        & valid_quantity
        & (data["Quantity"] < 0)
    )

    data["is_cancellation_exception"] = (
        data["is_cancellation"]
        & valid_quantity
        & (data["Quantity"] > 0)
    )

    data["is_missing_invoice"] = (
        data["InvoiceNo"].isna()
    )

    valid_numeric = data["is_valid_for_revenue"]

    # Recognize the specific bad-debt adjustment evidenced in this dataset.
    # Keep the rule narrow: exact description + negative UnitPrice.
    if "Description" in data.columns:
        normalized_description = (
            data["Description"]
            .astype("string")
            .str.strip()
            .str.casefold()
        )
        is_bad_debt_description = normalized_description.eq("adjust bad debt")
    else:
        is_bad_debt_description = pd.Series(False, index=data.index)

    data["is_bad_debt_adjustment"] = (
        data["is_negative_unit_price"]
        & is_bad_debt_description
    )

    data["is_negative_price_review"] = (
        data["is_negative_unit_price"]
        & ~data["is_bad_debt_adjustment"]
    )

    # Negative quantity records need separate interpretation.
    # A zero UnitPrice means the financial impact is unavailable;
    # it does not prove the record is a customer return.
    negative_quantity = (
        valid_numeric
        & (data["Quantity"] < 0)
        & (~data["is_cancellation"])
    )

    data["is_quantity_adjustment_candidate"] = (
        negative_quantity
        & (data["UnitPrice"] == 0)
    )

    data["is_return_candidate"] = (
        negative_quantity
        & (data["UnitPrice"] > 0)
    )

    # Backward-compatible alias for downstream code.
    # This flag means "return candidate", not confirmed customer return.
    data["is_return"] = data["is_return_candidate"]

    data["is_zero_quantity"] = (
        valid_numeric
        & (data["Quantity"] == 0)
    )

    data["is_sale"] = (
        valid_numeric
        & (data["Quantity"] > 0)
        & (~data["is_cancellation"])
    )

    # -------------------------------------------------
    # 4. Assign transaction type
    # -------------------------------------------------

    data["transaction_type"] = np.select(
        [
            data["is_invalid_numeric"],

            data["is_cancellation_exception"],

            data["is_cancellation"],

            data["is_bad_debt_adjustment"],

            data["is_negative_price_review"],

            data["is_quantity_adjustment_candidate"],

            data["is_return_candidate"],

            data["is_zero_quantity"],

            data["is_sale"]
        ],
        [
            "invalid_numeric",
            "cancellation_exception_positive_quantity",
            "cancellation",
            "bad_debt_adjustment",
            "negative_price_review",
            "quantity_adjustment_candidate",
            "return_candidate",
            "zero_quantity",
            "sale"
        ],
        default="unclassified"
    )

    # -------------------------------------------------
    # 5. Calculate raw line revenue
    # -------------------------------------------------

    data["_sis_revenue"] = (
        data["Quantity"] * data["UnitPrice"]
    )

    # -------------------------------------------------
    # 6. Calculate gross revenue
    # -------------------------------------------------

    data["gross_revenue"] = np.where(
        data["is_sale"],
        data["_sis_revenue"],
        0.0
    )

    # -------------------------------------------------
    # 7. Calculate return candidate value
    # -------------------------------------------------

    data["return_value"] = np.where(
        data["is_return_candidate"],
        data["_sis_revenue"].abs(),
        0.0
    )

    # -------------------------------------------------
    # 8. Calculate cancellation value
    # -------------------------------------------------

    data["cancellation_value"] = np.where(
        data["is_cancellation_effective"] & valid_numeric,
        data["_sis_revenue"].abs(),
        0.0
    )

    # Preserve bad-debt adjustments separately from sales revenue.
    data["bad_debt_adjustment_value"] = np.where(
        data["is_bad_debt_adjustment"],
        data["_sis_revenue"].abs(),
        0.0
    )

    # -------------------------------------------------
    # 9. Calculate net revenue
    # -------------------------------------------------

    data["net_revenue"] = (
        data["gross_revenue"]
        - data["return_value"]
        - data["cancellation_value"]
    )

    # This is an analytical view, not a replacement for net_revenue.
    data["net_revenue_after_bad_debt_adjustment"] = (
        data["net_revenue"] - data["bad_debt_adjustment_value"]
    )

    # -------------------------------------------------
    # 10. Calculate quantity metrics
    # -------------------------------------------------

    data["gross_quantity"] = np.where(
        data["is_sale"],
        data["Quantity"],
        0
    )

    data["return_quantity"] = np.where(
        data["is_return_candidate"],
        data["Quantity"].abs(),
        0
    )

    data["adjustment_quantity"] = np.where(
        data["is_quantity_adjustment_candidate"],
        data["Quantity"].abs(),
        0
    )

    data["cancellation_quantity"] = np.where(
        data["is_cancellation_effective"] & valid_numeric,
        data["Quantity"].abs(),
        0
    )

    data["net_quantity"] = (
        data["gross_quantity"]
        - data["return_quantity"]
        - data["cancellation_quantity"]
    )

    # -------------------------------------------------
    # 11. Preprocessing summary
    # -------------------------------------------------

    print("\n[1] PREPROCESSING SUMMARY")

    print(f"Original rows       : {len(df):,}")
    print(f"Processed rows      : {len(data):,}")

    print(
        f"Sales rows          : "
        f"{data['is_sale'].sum():,}"
    )

    print(
        f"Return candidates   : "
        f"{data['is_return_candidate'].sum():,}"
    )

    print(
        f"Adjustment candidates: "
        f"{data['is_quantity_adjustment_candidate'].sum():,}"
    )

    print(
        f"Cancellation rows   : "
        f"{data['is_cancellation'].sum():,}"
    )

    print(
        f"Zero quantity rows  : "
        f"{data['is_zero_quantity'].sum():,}"
    )

    print(
        f"Invalid numeric     : "
        f"{data['is_invalid_numeric'].sum():,}"
    )

    # -------------------------------------------------
    # 12. Revenue summary
    # -------------------------------------------------

    print("\n[2] REVENUE SUMMARY")

    print(
        f"Gross revenue       : "
        f"{data['gross_revenue'].sum():,.2f}"
    )

    print(
        f"Return candidate value: "
        f"{data['return_value'].sum():,.2f}"
    )

    print(
        f"Cancellation value  : "
        f"{data['cancellation_value'].sum():,.2f}"
    )

    print(
        f"Bad debt adjustment : "
        f"{data['bad_debt_adjustment_value'].sum():,.2f}"
    )

    print(
        f"Net revenue after bad debt: "
        f"{data['net_revenue_after_bad_debt_adjustment'].sum():,.2f}"
    )

    print(
        f"Net revenue         : "
        f"{data['net_revenue'].sum():,.2f}"
    )

    # -------------------------------------------------
    # 13. Quantity summary
    # -------------------------------------------------

    print("\n[3] QUANTITY SUMMARY")

    print(
        f"Gross quantity      : "
        f"{data['gross_quantity'].sum():,.0f}"
    )

    print(
        f"Return candidate qty: "
        f"{data['return_quantity'].sum():,.0f}"
    )

    print(
        f"Adjustment quantity : "
        f"{data['adjustment_quantity'].sum():,.0f}"
    )

    print(
        f"Cancellation qty    : "
        f"{data['cancellation_quantity'].sum():,.0f}"
    )

    print(
        f"Net quantity        : "
        f"{data['net_quantity'].sum():,.0f}"
    )

    print("\n" + "=" * 55)

    return data


# =====================================================
# 4. DATASET DIAGNOSTICS
# =====================================================

def diagnose_retail(data):
    """
    Generate additional diagnostics for retail data.
    """

    print("\n" + "=" * 55)
    print("       SIS RETAIL DIAGNOSTICS")
    print("=" * 55)

    diagnostics = {
        "total_rows": len(data),

        "sales_rows": int(
            data["is_sale"].sum()
        ),

        "cancellation_rows": int(
            data["is_cancellation"].sum()
        ),

        "effective_cancellation_rows": int(
            data["is_cancellation_effective"].sum()
        ),

        "cancellation_exception_rows": int(
            data["is_cancellation_exception"].sum()
        ),

        "return_candidate_rows": int(
            data["is_return_candidate"].sum()
        ),

        "quantity_adjustment_candidate_rows": int(
            data["is_quantity_adjustment_candidate"].sum()
        ),

        "zero_quantity_rows": int(
            data["is_zero_quantity"].sum()
        ),

        "invalid_quantity": int(
            data["is_invalid_quantity"].sum()
        ),

        "invalid_unit_price": int(
            data["is_invalid_unit_price"].sum()
        ),

        "negative_unit_price": int(
            data["is_negative_unit_price"].sum()
        ),

        "bad_debt_adjustment_rows": int(
            data["is_bad_debt_adjustment"].sum()
        ),

        "negative_price_review_rows": int(
            data["is_negative_price_review"].sum()
        ),

        "invalid_numeric_rows": int(
            data["is_invalid_numeric"].sum()
        ),

        "invalid_dates": int(
            data["InvoiceDate"].isna().sum()
        ),

        "missing_invoice_no": int(
            data["is_missing_invoice"].sum()
        ),

        "missing_customer_id": (
            int(data["CustomerID"].isna().sum())
            if "CustomerID" in data.columns
            else None
        ),

        "missing_description": (
            int(data["Description"].isna().sum())
            if "Description" in data.columns
            else None
        ),

        "zero_price_rows": int(
            (data["UnitPrice"] == 0).sum()
        ),

        "duplicate_rows": int(
            data.duplicated().sum()
        )
    }

    print("\n[1] DATA QUALITY DIAGNOSTICS")

    for key, value in diagnostics.items():
        print(f"{key}: {value}")

    print("\n[2] TRANSACTION DISTRIBUTION")

    print(
        data["transaction_type"]
        .value_counts(dropna=False)
    )

    print("\n[3] REVENUE DIAGNOSTICS")

    print(
        f"Gross revenue: "
        f"{data['gross_revenue'].sum():,.2f}"
    )

    print(
        f"Return candidate value: "
        f"{data['return_value'].sum():,.2f}"
    )

    print(
        f"Cancellation value: "
        f"{data['cancellation_value'].sum():,.2f}"
    )

    print(
        f"Net revenue: "
        f"{data['net_revenue'].sum():,.2f}"
    )

    print("\n" + "=" * 55)

    return diagnostics


# =====================================================
# 5. TEMPORAL AGGREGATION
# =====================================================

def aggregate_daily_sales(data):
    """
    Aggregate transaction records into daily business metrics.

    Invalid dates are excluded from temporal aggregation,
    but remain in the processed transaction dataset.
    """

    print("\n" + "=" * 55)
    print("       SIS DAILY SALES AGGREGATION")
    print("=" * 55)

    required_columns = [
        "InvoiceDate",
        "InvoiceNo",
        "gross_revenue",
        "return_value",
        "cancellation_value",
        "bad_debt_adjustment_value",
        "net_revenue_after_bad_debt_adjustment",
        "net_revenue",
        "gross_quantity",
        "return_quantity",
        "adjustment_quantity",
        "cancellation_quantity",
        "net_quantity",
        "is_sale",
        "is_return_candidate",
        "is_quantity_adjustment_candidate",
        "is_cancellation",
        "is_cancellation_effective",
        "is_cancellation_exception"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing aggregation columns: {missing_columns}"
        )

    # -------------------------------------------------
    # 1. Exclude invalid dates
    # -------------------------------------------------

    valid_data = data.dropna(
        subset=["InvoiceDate"]
    ).copy()

    # Handle datasets with no valid dates
    if valid_data.empty:

        print("\nNo valid dates available for aggregation.")

        empty = pd.DataFrame(
            columns=[
                "gross_revenue",
                "return_value",
                "cancellation_value",
                "bad_debt_adjustment_value",
                "net_revenue_after_bad_debt_adjustment",
                "net_revenue",
                "gross_quantity",
                "return_quantity",
                "adjustment_quantity",
                "cancellation_quantity",
                "net_quantity",
                "transaction_count",
                "line_count",
                "sales_line_count",
                "return_candidate_line_count",
                "adjustment_candidate_line_count",
                "cancellation_line_count",
                "cancellation_exception_line_count"
            ],
            index=pd.DatetimeIndex([], name="date")
        )

        if "CustomerID" in data.columns:
            empty["unique_customers"] = pd.Series(
                dtype="int64"
            )

        return empty

    # -------------------------------------------------
    # 2. Create daily period
    # -------------------------------------------------

    valid_data["date"] = (
        valid_data["InvoiceDate"].dt.normalize()
    )

    # -------------------------------------------------
    # 3. Aggregate daily metrics
    # -------------------------------------------------

    daily = valid_data.groupby("date").agg(
        gross_revenue=("gross_revenue", "sum"),

        return_value=("return_value", "sum"),

        cancellation_value=("cancellation_value", "sum"),

        bad_debt_adjustment_value=("bad_debt_adjustment_value", "sum"),

        net_revenue_after_bad_debt_adjustment=(
            "net_revenue_after_bad_debt_adjustment",
            "sum"
        ),

        net_revenue=("net_revenue", "sum"),

        gross_quantity=("gross_quantity", "sum"),

        return_quantity=("return_quantity", "sum"),

        adjustment_quantity=("adjustment_quantity", "sum"),

        cancellation_quantity=("cancellation_quantity", "sum"),

        net_quantity=("net_quantity", "sum"),

        transaction_count=("InvoiceNo", "nunique"),

        line_count=("InvoiceNo", "size"),

        sales_line_count=("is_sale", "sum"),

        return_candidate_line_count=("is_return_candidate", "sum"),

        adjustment_candidate_line_count=(
            "is_quantity_adjustment_candidate",
            "sum"
        ),

        cancellation_line_count=("is_cancellation_effective", "sum"),

        cancellation_exception_line_count=(
            "is_cancellation_exception",
            "sum"
        )
    )

    # -------------------------------------------------
    # 4. Count unique customers
    # -------------------------------------------------

    if "CustomerID" in valid_data.columns:

        customer_count = (
            valid_data.groupby("date")["CustomerID"]
            .nunique()
        )

        daily["unique_customers"] = customer_count

    # -------------------------------------------------
    # 5. Create complete daily calendar
    # -------------------------------------------------

    full_dates = pd.date_range(
        start=daily.index.min(),
        end=daily.index.max(),
        freq="D"
    )

    daily = daily.reindex(full_dates)

    daily.index.name = "date"

    # -------------------------------------------------
    # 6. Fill days without transactions
    # -------------------------------------------------

    daily = daily.fillna(0)

    # -------------------------------------------------
    # 7. Display summary
    # -------------------------------------------------

    print("\n[1] DAILY AGGREGATION")

    print(
        f"Daily observations: {len(daily):,}"
    )

    print("\n[2] DAILY DATA PREVIEW")

    print(
        daily.head(10)
    )

    print("\n[3] TEMPORAL SUMMARY")

    print(
        f"Start date: {daily.index.min().date()}"
    )

    print(
        f"End date: {daily.index.max().date()}"
    )

    print(
        f"Days without transactions: "
        f"{(daily['line_count'] == 0).sum():,}"
    )

    print("\n" + "=" * 55)

    return daily


# =====================================================
# 6. COMPLETE PREPROCESSING PIPELINE
# =====================================================

def run_preprocessing(df):
    """
    Execute the complete SIS preprocessing pipeline.

    Pipeline stages:
    1. Transaction preprocessing and financial metrics.
    2. StockCode pattern classification.
    3. Business category classification and record quality flags.
    4. Dataset diagnostics.
    5. Daily sales aggregation.

    The input DataFrame is not modified. The returned
    processed_data contains all transaction, classification,
    and record-quality columns.
    """

    # Local import avoids introducing a module-level dependency
    # while keeping business classification in its own module.
    from src.business_classification import (
        classify_business_categories
    )

    print("\n" + "=" * 60)
    print("       SIS COMPLETE PREPROCESSING PIPELINE")
    print("=" * 60)

    # 1. Normalize transaction data and calculate financial metrics.
    processed_data = preprocess_retail(df)

    # 2. Classify StockCode patterns.
    processed_data = classify_stockcode_patterns(
        processed_data
    )

    # 3. Assign business categories and record-quality flags.
    processed_data = classify_business_categories(
        processed_data
    )

    # 4. Generate diagnostics from the fully enriched dataset.
    diagnostics = diagnose_retail(
        processed_data
    )

    # 5. Aggregate daily transaction metrics.
    daily_data = aggregate_daily_sales(
        processed_data
    )

    print("\n[INFO] Complete SIS preprocessing pipeline finished.")
    print(f"[INFO] Processed rows: {len(processed_data):,}")
    print(f"[INFO] Processed columns: {len(processed_data.columns):,}")

    return {
        "processed_data": processed_data,
        "diagnostics": diagnostics,
        "daily_data": daily_data
    }


# =====================================================
# 7. SPECIAL STOCKCODE ANALYSIS
# =====================================================

def analyze_special_stock_codes(data):
    """
    Investigate non-numeric StockCode values.

    Note:
    This includes alphanumeric product codes.
    Not every non-numeric code is a special transaction.
    """

    if "StockCode" not in data.columns:
        raise ValueError("StockCode column not found.")

    codes = (
        data["StockCode"]
        .astype("string")
        .str.strip()
    )

    special_codes = (
        codes.notna()
        & ~codes.str.fullmatch(r"\d+", na=False)
    )

    special = data[special_codes].copy()

    print("\n" + "=" * 55)
    print("       SIS NON-NUMERIC STOCKCODE ANALYSIS")
    print("=" * 55)

    print("\n[1] NON-NUMERIC STOCKCODE SUMMARY")

    print(f"Total rows: {len(special):,}")

    print(
        f"Unique codes: {special['StockCode'].nunique():,}"
    )

    print("\n[2] MOST FREQUENT CODES")

    aggregation = {
        "line_count": ("StockCode", "size")
    }

    if "Description" in special.columns:
        aggregation["description"] = (
            "Description",
            "first"
        )

    if "Quantity" in special.columns:
        aggregation["total_quantity"] = (
            "Quantity",
            "sum"
        )

    if "_sis_revenue" in special.columns:
        aggregation["total_revenue"] = (
            "_sis_revenue",
            "sum"
        )

    if "UnitPrice" in special.columns:
        aggregation["avg_price"] = (
            "UnitPrice",
            "mean"
        )

    summary = (
        special.groupby("StockCode")
        .agg(**aggregation)
        .sort_values("line_count", ascending=False)
        .head(25)
    )

    print(summary.to_string())

    if "UnitPrice" in special.columns:

        print("\n[3] ZERO PRICE SPECIAL CODES")

        print(
            special.loc[
                special["UnitPrice"] == 0,
                "StockCode"
            ]
            .value_counts()
            .head(25)
        )

    print("\n" + "=" * 55)

    return summary


# =====================================================
# 8. STOCKCODE CLASSIFICATION
# =====================================================

def classify_stockcode_patterns(data):
    """
    Classify StockCode into four categories:

    - numeric_product
    - alphanumeric_product
    - known_special
    - other

    Missing StockCode receives a separate category.
    """

    if "StockCode" not in data.columns:
        raise ValueError("StockCode column not found.")

    codes = (
        data["StockCode"]
        .astype("string")
        .str.strip()
    )

    codes_upper = codes.str.upper()

    missing = codes.isna() | codes.eq("")

    numeric = codes.str.fullmatch(
        r"\d+",
        na=False
    )

    alphanumeric = codes.str.fullmatch(
        r"\d+[A-Za-z]+",
        na=False
    )

    known_special = codes_upper.isin(
        KNOWN_SPECIAL_CODES
    )

    data = data.copy()

    data["stockcode_category"] = "other"

    data.loc[
        missing,
        "stockcode_category"
    ] = "missing_stockcode"

    data.loc[
        numeric & ~missing,
        "stockcode_category"
    ] = "numeric_product"

    data.loc[
        alphanumeric & ~missing,
        "stockcode_category"
    ] = "alphanumeric_product"

    data.loc[
        known_special & ~missing,
        "stockcode_category"
    ] = "known_special"

    print("\n" + "=" * 55)
    print("       SIS STOCKCODE CLASSIFICATION")
    print("=" * 55)

    print("\n[1] CATEGORY DISTRIBUTION")

    print(
        data["stockcode_category"]
        .value_counts(dropna=False)
    )

    print("\n[2] KNOWN SPECIAL CODES")

    special = data[
        data["stockcode_category"] == "known_special"
    ]

    if not special.empty:

        aggregation = {
            "rows": ("StockCode", "size")
        }

        if "Description" in special.columns:
            aggregation["description"] = (
                "Description",
                "first"
            )

        if "_sis_revenue" in special.columns:
            aggregation["revenue"] = (
                "_sis_revenue",
                "sum"
            )

        print(
            special.groupby("StockCode")
            .agg(**aggregation)
            .sort_values("rows", ascending=False)
            .to_string()
        )

    else:
        print("No known special codes found.")

    print("\n[3] UNCLASSIFIED CODES")

    unknown = data[
        data["stockcode_category"] == "other"
    ]

    print(
        unknown["StockCode"]
        .value_counts()
        .head(30)
    )

    print("\n" + "=" * 55)

    return data


# =====================================================
# 9. UNKNOWN STOCKCODE INVESTIGATION
# =====================================================

def inspect_unknown_stockcodes(data):
    """
    Generate a detailed profile of unclassified StockCodes.
    """

    if "stockcode_category" not in data.columns:
        raise ValueError(
            "Run classify_stockcode_patterns() first."
        )

    unknown = data[
        data["stockcode_category"] == "other"
    ].copy()

    print("\n" + "=" * 55)
    print("       SIS UNKNOWN STOCKCODE INVESTIGATION")
    print("=" * 55)

    if unknown.empty:

        print("\nNo unknown StockCodes found.")

        return pd.DataFrame()

    aggregation = {
        "rows": ("StockCode", "size")
    }

    if "Description" in unknown.columns:

        aggregation["descriptions"] = (
            "Description",
            lambda x: ", ".join(
                x.dropna()
                .astype(str)
                .unique()[:5]
            )
        )

    if "Quantity" in unknown.columns:

        aggregation["positive_qty"] = (
            "Quantity",
            lambda x: (x > 0).sum()
        )

        aggregation["negative_qty"] = (
            "Quantity",
            lambda x: (x < 0).sum()
        )

    if "UnitPrice" in unknown.columns:

        aggregation["zero_price"] = (
            "UnitPrice",
            lambda x: (x == 0).sum()
        )

    if "_sis_revenue" in unknown.columns:

        aggregation["revenue"] = (
            "_sis_revenue",
            "sum"
        )

    summary = (
        unknown.groupby("StockCode")
        .agg(**aggregation)
        .sort_values("rows", ascending=False)
    )

    print("\n[1] UNKNOWN CODE PROFILE")

    print(
        summary.to_string()
    )

    print("\n[2] SUMMARY")

    print(
        f"Unknown rows: {len(unknown):,}"
    )

    print(
        f"Unique codes: {unknown['StockCode'].nunique():,}"
    )

    if "Description" in unknown.columns:

        print(
            f"Missing descriptions: "
            f"{unknown['Description'].isna().sum():,}"
        )

    print("\n" + "=" * 55)

    return summary
