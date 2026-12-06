
import pandas as pd
import numpy as np

from src.data_loader import load_dataset


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATASET_PATH = "data/raw/online_retail_II.xlsx"

SAMPLE_SIZE = 30

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice"
]


# =====================================================
# 2. LOAD AND VALIDATE DATA
# =====================================================

def load_data():

    df = load_dataset(DATASET_PATH)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df.copy()

    data["InvoiceNo"] = (
        data["InvoiceNo"]
        .astype("string")
        .str.strip()
    )

    data["Quantity"] = pd.to_numeric(
        data["Quantity"],
        errors="coerce"
    )

    data["UnitPrice"] = pd.to_numeric(
        data["UnitPrice"],
        errors="coerce"
    )

    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"],
        errors="coerce"
    )

    return data


# =====================================================
# 3. IDENTIFY TRANSACTION CATEGORIES
# =====================================================

def classify_transactions(data):

    data = data.copy()

    data["is_cancellation_prefix"] = (
        data["InvoiceNo"]
        .str.upper()
        .str.startswith("C", na=False)
    )

    data["is_negative_quantity"] = (
        data["Quantity"] < 0
    )

    data["is_positive_quantity"] = (
        data["Quantity"] > 0
    )

    data["is_zero_quantity"] = (
        data["Quantity"] == 0
    )

    data["is_negative_price"] = (
        data["UnitPrice"] < 0
    )

    data["is_zero_price"] = (
        data["UnitPrice"] == 0
    )

    data["is_positive_price"] = (
        data["UnitPrice"] > 0
    )

    return data


# =====================================================
# 4. GENERAL TRANSACTION SUMMARY
# =====================================================

def transaction_summary(data):

    print("\n" + "=" * 65)
    print("       CANCELLATION & RETURN AUDIT")
    print("=" * 65)

    print("\n[1] GENERAL TRANSACTION SUMMARY")

    print(f"Total rows: {len(data):,}")

    print(
        f"Cancellation prefix rows: "
        f"{data['is_cancellation_prefix'].sum():,}"
    )

    print(
        f"Negative quantity rows: "
        f"{data['is_negative_quantity'].sum():,}"
    )

    print(
        f"Positive quantity rows: "
        f"{data['is_positive_quantity'].sum():,}"
    )

    print(
        f"Zero quantity rows: "
        f"{data['is_zero_quantity'].sum():,}"
    )


# =====================================================
# 5. QUANTITY AND INVOICE ANALYSIS
# =====================================================

def negative_quantity_analysis(data):

    print("\n[2] NEGATIVE QUANTITY ANALYSIS")

    negative = data[
        data["is_negative_quantity"]
    ].copy()

    print(f"Total negative quantity rows: {len(negative):,}")

    if negative.empty:
        print("No negative quantity records found.")
        return negative

    print("\nNegative quantity by invoice prefix:")

    print(
        negative.groupby(
            "is_cancellation_prefix",
            dropna=False
        )
        .agg(
            rows=("InvoiceNo", "size"),
            total_quantity=("Quantity", "sum"),
            unique_invoices=("InvoiceNo", "nunique")
        )
        .to_string()
    )

    print("\nNegative quantity by UnitPrice category:")

    negative["price_category"] = np.select(
        [
            negative["UnitPrice"] < 0,
            negative["UnitPrice"] == 0,
            negative["UnitPrice"] > 0
        ],
        [
            "negative_price",
            "zero_price",
            "positive_price"
        ],
        default="invalid_price"
    )

    print(
        negative["price_category"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nNegative quantity by cancellation status:")

    print(
        negative.groupby(
            "is_cancellation_prefix"
        )
        .agg(
            rows=("Quantity", "size"),
            total_quantity=("Quantity", "sum"),
            total_absolute_quantity=(
                "Quantity",
                lambda x: x.abs().sum()
            )
        )
        .to_string()
    )

    return negative


# =====================================================
# 6. NON-CANCELLATION RETURN CANDIDATES
# =====================================================

def return_candidate_analysis(data):

    print("\n[3] NON-CANCELLATION NEGATIVE QUANTITY")

    candidates = data[
        data["is_negative_quantity"]
        & ~data["is_cancellation_prefix"]
    ].copy()

    print(
        f"Non-cancellation negative quantity rows: "
        f"{len(candidates):,}"
    )

    if candidates.empty:
        print("No candidates found.")
        return candidates

    print("\nUnitPrice distribution:")

    print(
        candidates["UnitPrice"]
        .describe()
        .to_string()
    )

    print("\nDescription frequency:")

    print(
        candidates["Description"]
        .value_counts(dropna=False)
        .head(30)
        .to_string()
    )

    print("\nSample records:")

    print(
        candidates[
            [
                "InvoiceNo",
                "StockCode",
                "Description",
                "Quantity",
                "InvoiceDate",
                "UnitPrice",
                "Country"
            ]
        ]
        .head(SAMPLE_SIZE)
        .to_string(index=False)
    )

    return candidates


# =====================================================
# 7. CANCELLATION ANALYSIS
# =====================================================

def cancellation_analysis(data):

    print("\n[4] CANCELLATION ANALYSIS")

    cancellations = data[
        data["is_cancellation_prefix"]
    ].copy()

    print(
        f"Cancellation rows: {len(cancellations):,}"
    )

    if cancellations.empty:
        print("No cancellation records found.")
        return cancellations

    cancellations["line_revenue"] = (
        cancellations["Quantity"]
        * cancellations["UnitPrice"]
    )

    print("\nCancellation quantity distribution:")

    print(
        cancellations["Quantity"]
        .describe()
        .to_string()
    )

    print("\nCancellation UnitPrice distribution:")

    print(
        cancellations["UnitPrice"]
        .describe()
        .to_string()
    )

    print("\nCancellation by quantity sign:")

    print(
        np.select(
            [
                cancellations["Quantity"] < 0,
                cancellations["Quantity"] == 0,
                cancellations["Quantity"] > 0
            ],
            [
                "negative",
                "zero",
                "positive"
            ],
            default="invalid"
        ).tolist()
    )

    print("\nCancellation revenue:")

    print(
        f"Raw line revenue: "
        f"{cancellations['line_revenue'].sum():,.2f}"
    )

    print(
        f"Absolute line value: "
        f"{cancellations['line_revenue'].abs().sum():,.2f}"
    )

    print("\nCancellation samples:")

    print(
        cancellations[
            [
                "InvoiceNo",
                "StockCode",
                "Description",
                "Quantity",
                "UnitPrice",
                "line_revenue"
            ]
        ]
        .head(SAMPLE_SIZE)
        .to_string(index=False)
    )

    return cancellations


# =====================================================
# 8. TRANSACTION DESCRIPTION INVESTIGATION
# =====================================================

def description_investigation(data):

    print("\n[5] NEGATIVE QUANTITY DESCRIPTION INVESTIGATION")

    negative = data[
        data["is_negative_quantity"]
    ].copy()

    if negative.empty:
        print("No negative quantity records.")
        return

    print(
        negative.groupby(
            "Description",
            dropna=False
        )
        .agg(
            rows=("Quantity", "size"),
            total_quantity=("Quantity", "sum"),
            avg_price=("UnitPrice", "mean")
        )
        .sort_values(
            "rows",
            ascending=False
        )
        .head(30)
        .to_string()
    )


# =====================================================
# 9. FINAL SUMMARY
# =====================================================

def final_summary(data, negative, returns, cancellations):

    print("\n" + "=" * 65)
    print("       FINAL CANCELLATION & RETURN SUMMARY")
    print("=" * 65)

    print(f"Total dataset rows: {len(data):,}")

    print(
        f"Negative quantity rows: "
        f"{len(negative):,}"
    )

    print(
        f"Non-cancellation negative quantity: "
        f"{len(returns):,}"
    )

    print(
        f"Cancellation rows: "
        f"{len(cancellations):,}"
    )

    print("\nIMPORTANT:")
    print("- Negative quantity does not automatically confirm a return.")
    print("- Invoice prefix C is a cancellation candidate indicator.")
    print("- Zero UnitPrice does not establish transaction meaning.")
    print("- No source records have been deleted.")
    print("- Classification decisions require further validation.")

    print("\n" + "=" * 65)


# =====================================================
# 10. MAIN EXECUTION
# =====================================================

def main():

    data = load_data()

    data = classify_transactions(data)

    transaction_summary(data)

    negative = negative_quantity_analysis(data)

    returns = return_candidate_analysis(data)

    cancellations = cancellation_analysis(data)

    description_investigation(data)

    final_summary(
        data,
        negative,
        returns,
        cancellations
    )


if __name__ == "__main__":
    main()
