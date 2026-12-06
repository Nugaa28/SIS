
import sys
from pathlib import Path

import pandas as pd

# ==============================================
# 1. PROJECT PATH
# ==============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ==============================================
# 2. IMPORT MODULES
# ==============================================

from src.data_loader import load_dataset
from src.preprocessing import (
    preprocess_retail,
    classify_stockcode_patterns
)
from src.business_classification import (
    classify_business_categories
)


# ==============================================
# 3. MAIN FUNCTION
# ==============================================

def main():

    print("\n" + "=" * 60)
    print("       SIS UNVERIFIED RECORDS INVESTIGATION")
    print("=" * 60)

    # ------------------------------------------
    # Load dataset
    # ------------------------------------------

    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "online_retail_II.xlsx"
    )

    data = load_dataset(dataset_path)

    print("\nDataset loaded:", data.shape)

    # ------------------------------------------
    # Preprocessing
    # ------------------------------------------

    processed = preprocess_retail(data)

    # ------------------------------------------
    # StockCode classification
    # ------------------------------------------

    processed = classify_stockcode_patterns(processed)

    # ------------------------------------------
    # Business classification
    # ------------------------------------------

    classified = classify_business_categories(processed)

    # ------------------------------------------
    # Extract unverified records
    # ------------------------------------------

    unverified = classified[
        classified["business_category"] == "unverified"
    ].copy()

    print("\n[1] UNVERIFIED SUMMARY")

    print("Total rows:", len(unverified))
    print("Unique StockCodes:", unverified["StockCode"].nunique())

    # ------------------------------------------
    # Detailed records
    # ------------------------------------------

    print("\n[2] UNVERIFIED RECORD DETAILS")

    columns = [
        "InvoiceNo",
        "InvoiceDate",
        "StockCode",
        "Description",
        "stockcode_category",
        "Quantity",
        "UnitPrice",
        "_sis_revenue"
    ]

    available_columns = [
        col for col in columns
        if col in unverified.columns
    ]

    details = unverified[available_columns].copy()

    print(details.to_string(index=False))

    # ------------------------------------------
    # Group by StockCode and Description
    # ------------------------------------------

    print("\n[3] GROUPED INVESTIGATION")

    grouped = (
        unverified
        .groupby(
            ["StockCode", "Description"],
            dropna=False
        )
        .agg(
            rows=("StockCode", "size"),
            total_quantity=("Quantity", "sum"),
            total_revenue=("_sis_revenue", "sum"),
            min_price=("UnitPrice", "min"),
            max_price=("UnitPrice", "max")
        )
        .sort_values(
            "rows",
            ascending=False
        )
    )

    print(grouped.to_string())

    # ------------------------------------------
    # Save results
    # ------------------------------------------

    output_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    detail_path = (
        output_dir
        / "unverified_records_detail.csv"
    )

    grouped_path = (
        output_dir
        / "unverified_records_summary.csv"
    )

    details.to_csv(
        detail_path,
        index=False
    )

    grouped.to_csv(
        grouped_path
    )

    print("\n[4] OUTPUT")

    print("Detail:", detail_path)
    print("Summary:", grouped_path)

    print("\nINVESTIGATION COMPLETED")


# ==============================================
# 4. ENTRY POINT
# ==============================================

if __name__ == "__main__":
    main()
