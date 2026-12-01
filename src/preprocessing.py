
import pandas as pd
import numpy as np


# =====================================================
# 1. DATA PREPROCESSING
# =====================================================

def preprocess_retail(df):
    """
    Prepare retail transaction data without modifying
    the original dataset.
    """

    print("\n" + "=" * 55)
    print("       SIS DATA PREPROCESSING")
    print("=" * 55)

    data = df.copy()

    required_columns = [
        "InvoiceNo",
        "Quantity",
        "InvoiceDate",
        "UnitPrice"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # 1. Normalize data types
    data["InvoiceNo"] = (
        data["InvoiceNo"].astype("string").str.strip()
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

    # 2. Identify cancellations
    data["is_cancellation"] = (
        data["InvoiceNo"]
        .str.upper()
        .str.startswith("C", na=False)
    )

    # 3. Identify negative quantity
    data["is_return"] = (
        (data["Quantity"] < 0)
        & (~data["is_cancellation"])
    )

    # 4. Calculate raw line revenue
    data["_sis_revenue"] = (
        data["Quantity"] * data["UnitPrice"]
    )

    # 5. Calculate gross revenue
    data["gross_revenue"] = np.where(
        (data["Quantity"] > 0)
        & (~data["is_cancellation"]),
        data["_sis_revenue"].clip(lower=0),
        0
    )

    # 6. Calculate return value
    data["return_value"] = np.where(
        data["is_return"],
        data["_sis_revenue"].abs(),
        0
    )

    # 7. Calculate cancellation value
    data["cancellation_value"] = np.where(
        data["is_cancellation"],
        data["_sis_revenue"].abs(),
        0
    )

    # 8. Calculate signed net revenue
    data["net_revenue"] = np.where(
        data["is_cancellation"],
        -data["_sis_revenue"].abs(),
        data["_sis_revenue"]
    )

    # 9. Calculate net quantity
    data["net_quantity"] = np.where(
        data["is_cancellation"],
        -data["Quantity"].abs(),
        data["Quantity"]
    )

    print("\n[1] PREPROCESSING SUMMARY")
    print(f"Original rows      : {len(df):,}")
    print(f"Processed rows     : {len(data):,}")
    print(
        f"Cancellation rows  : "
        f"{data['is_cancellation'].sum():,}"
    )
    print(
        f"Return rows        : "
        f"{data['is_return'].sum():,}"
    )

    print("\n[2] REVENUE SUMMARY")
    print(
        f"Gross revenue      : "
        f"{data['gross_revenue'].sum():,.2f}"
    )
    print(
        f"Return value       : "
        f"{data['return_value'].sum():,.2f}"
    )
    print(
        f"Cancellation value : "
        f"{data['cancellation_value'].sum():,.2f}"
    )
    print(
        f"Net revenue        : "
        f"{data['net_revenue'].sum():,.2f}"
    )

    print("\n" + "=" * 55)

    return data


# =====================================================
# 2. DATASET DIAGNOSTICS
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
        "cancellation_rows": int(
            data["is_cancellation"].sum()
        ),
        "return_rows": int(
            data["is_return"].sum()
        ),
        "negative_quantity_rows": int(
            (data["Quantity"] < 0).sum()
        ),
        "invalid_dates": int(
            data["InvoiceDate"].isna().sum()
        ),
        "missing_customer_id": (
            int(data["CustomerID"].isna().sum())
            if "CustomerID" in data.columns
            else None
        ),
        "duplicate_rows": int(
            data.duplicated().sum()
        )
    }

    print("\n[1] TRANSACTION DIAGNOSTICS")

    for key, value in diagnostics.items():
        print(f"{key}: {value}")

    print("\n[2] REVENUE DIAGNOSTICS")

    print(
        f"Gross revenue: "
        f"{data['gross_revenue'].sum():,.2f}"
    )

    print(
        f"Net revenue: "
        f"{data['net_revenue'].sum():,.2f}"
    )

    print("\n" + "=" * 55)

    return diagnostics


# =====================================================
# 3. TEMPORAL AGGREGATION
# =====================================================

def aggregate_daily_sales(data):
    """
    Aggregate transaction records into daily business metrics.
    """

    print("\n" + "=" * 55)
    print("       SIS DAILY SALES AGGREGATION")
    print("=" * 55)

    # Remove invalid dates for temporal analysis only
    valid_data = data.dropna(
        subset=["InvoiceDate"]
    ).copy()

    # Create daily period
    valid_data["date"] = (
        valid_data["InvoiceDate"].dt.normalize()
    )

    # Aggregate daily metrics
    daily = valid_data.groupby("date").agg(
        gross_revenue=("gross_revenue", "sum"),
        return_value=("return_value", "sum"),
        cancellation_value=("cancellation_value", "sum"),
        net_revenue=("net_revenue", "sum"),
        gross_quantity=("Quantity", lambda x: x.clip(lower=0).sum()),
        net_quantity=("net_quantity", "sum"),
        transaction_count=("InvoiceNo", "nunique"),
        line_count=("InvoiceNo", "size")
    )

    if "CustomerID" in valid_data.columns:

        customer_count = valid_data.groupby(
            "date"
        )["CustomerID"].nunique()

        daily["unique_customers"] = customer_count

    # Create complete daily calendar
    full_dates = pd.date_range(
        start=daily.index.min(),
        end=daily.index.max(),
        freq="D"
    )

    daily = daily.reindex(full_dates)

    daily.index.name = "date"

    # Fill zero for days without transactions
    daily = daily.fillna(0)

    print("\n[1] DAILY AGGREGATION")
    print(f"Daily observations: {len(daily):,}")

    print("\n[2] DAILY DATA PREVIEW")
    print(daily.head(10))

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
# 4. COMPLETE PREPROCESSING PIPELINE
# =====================================================

def run_preprocessing(df):

    processed_data = preprocess_retail(df)

    diagnostics = diagnose_retail(
        processed_data
    )

    daily_data = aggregate_daily_sales(
        processed_data
    )

    return {
        "processed_data": processed_data,
        "diagnostics": diagnostics,
        "daily_data": daily_data
    }

def analyze_special_stock_codes(data):

    special_codes = (
        data["StockCode"]
        .astype(str)
        .str.contains(r"[^0-9]", regex=True, na=False)
    )

    special = data[special_codes].copy()

    print("\n" + "=" * 55)
    print("       SIS SPECIAL STOCKCODE ANALYSIS")
    print("=" * 55)

    print("\n[1] SPECIAL STOCKCODE SUMMARY")
    print(f"Total rows: {len(special):,}")
    print(
        f"Unique codes: {special['StockCode'].nunique():,}"
    )

    print("\n[2] MOST FREQUENT SPECIAL CODES")

    print(
        special.groupby("StockCode")
        .agg(
            line_count=("StockCode", "size"),
            description=("Description", "first"),
            total_quantity=("Quantity", "sum"),
            total_revenue=("_sis_revenue", "sum"),
            avg_price=("UnitPrice", "mean")
        )
        .sort_values("line_count", ascending=False)
        .head(25)
        .to_string()
    )

    print("\n[3] ZERO PRICE SPECIAL CODES")

    print(
        special[special["UnitPrice"] == 0]
        ["StockCode"]
        .value_counts()
        .head(25)
    )

    print("\n" + "=" * 55)


def classify_stockcode_patterns(data):

    codes = data["StockCode"].astype(str).str.strip()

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
    known_special = codes.isin([
        "POST", "DOT", "M", "D",
        "CRUK", "BANK CHARGES",
        "AMAZONFEE", "S"
    ])

    # Kode lain yang belum terklasifikasi
    other = ~(alphanumeric | numeric | known_special)

    data = data.copy()

    data["stockcode_category"] = "other"
    data.loc[numeric, "stockcode_category"] = "numeric_product"
    data.loc[alphanumeric, "stockcode_category"] = "alphanumeric_product"
    data.loc[known_special, "stockcode_category"] = "known_special"

    print("\n" + "=" * 55)
    print("       SIS STOCKCODE CLASSIFICATION")
    print("=" * 55)

    print("\n[1] CATEGORY DISTRIBUTION")

    print(
        data["stockcode_category"]
        .value_counts()
    )

    print("\n[2] KNOWN SPECIAL CODES")

    print(
        data[data["stockcode_category"] == "known_special"]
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
        data.loc[other, "StockCode"]
        .value_counts()
        .head(30)
    )

    print("\n" + "=" * 55)


    print("\n[4] UNCLASSIFIED CODE DETAILS")

    print(
        data.loc[
            data["stockcode_category"] == "other"
        ]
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


    return data


def inspect_unknown_stockcodes(data):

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
            positive_qty=(
                "Quantity",
                lambda x: (x > 0).sum()
            ),
            negative_qty=(
                "Quantity",
                lambda x: (x < 0).sum()
            ),
            zero_price=(
                "UnitPrice",
                lambda x: (x == 0).sum()
            ),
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
