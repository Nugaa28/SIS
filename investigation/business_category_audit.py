
# ==============================================
# SIS BUSINESS CATEGORY AUDIT V3
# ==============================================

import sys
from pathlib import Path

print("[START] Business Category Audit V3")

# ==============================================
# 1. PROJECT PATH
# ==============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

print("[INFO] Project root:", PROJECT_ROOT)


# ==============================================
# 2. IMPORT MODULES
# ==============================================

print("[INFO] Importing modules...")

from src.data_loader import load_dataset

from src.preprocessing import (
    preprocess_retail,
    classify_stockcode_patterns
)

from src.business_classification import (
    classify_business_categories,
    print_business_category_report
)

print("[SUCCESS] Modules imported.")


# ==============================================
# 3. MAIN FUNCTION
# ==============================================

def main():

    print("\n" + "=" * 60)
    print("       SIS BUSINESS CATEGORY AUDIT V3")
    print("=" * 60)

    # ------------------------------------------
    # STEP 1: LOAD DATASET
    # ------------------------------------------

    print("\n[1] LOADING DATASET")

    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "online_retail_II.xlsx"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    data = load_dataset(dataset_path)

    print("[SUCCESS] Dataset loaded.")
    print("Rows:", len(data))
    print("Columns:", len(data.columns))

    # ------------------------------------------
    # STEP 2: PREPROCESSING
    # ------------------------------------------

    print("\n[2] DATA PREPROCESSING")

    processed_data = preprocess_retail(data)

    print("[SUCCESS] Preprocessing completed.")
    print("Processed shape:", processed_data.shape)

    # ------------------------------------------
    # STEP 3: STOCKCODE CLASSIFICATION
    # ------------------------------------------

    print("\n[3] STOCKCODE CLASSIFICATION")

    processed_data = classify_stockcode_patterns(
        processed_data
    )

    print("[SUCCESS] StockCode classification completed.")

    # ------------------------------------------
    # STEP 4: BUSINESS CLASSIFICATION
    # ------------------------------------------

    print("\n[4] BUSINESS CLASSIFICATION")

    classified_data = classify_business_categories(
        processed_data
    )

    print("[SUCCESS] Business classification completed.")

    # ------------------------------------------
    # STEP 5: BUSINESS CATEGORY REPORT
    # ------------------------------------------

    print("\n[5] BUSINESS CATEGORY REPORT")

    print_business_category_report(
        classified_data
    )

    # ------------------------------------------
    # STEP 6: UNVERIFIED INVESTIGATION
    # ------------------------------------------

    print("\n[6] UNVERIFIED RECORD INVESTIGATION")

    unverified = classified_data[
        classified_data["business_category"] == "unverified"
    ]

    print("Unverified rows:", len(unverified))

    print(
        "Unique StockCodes:",
        unverified["StockCode"].nunique()
    )

    if not unverified.empty:

        summary = (
            unverified
            .groupby(
                ["StockCode", "Description"],
                dropna=False
            )
            .agg(
                rows=("StockCode", "size"),
                quantity=("Quantity", "sum"),
                revenue=("_sis_revenue", "sum")
            )
            .sort_values(
                "rows",
                ascending=False
            )
        )

        print("\nUnverified details:")
        print(summary.to_string())

    # ------------------------------------------
    # STEP 7: RECORD QUALITY INVESTIGATION
    # ------------------------------------------

    print("\n[7] RECORD QUALITY INVESTIGATION")

    print("\nRecord quality distribution:")

    print(
        classified_data["record_quality"]
        .value_counts()
        .to_string()
    )

    # ------------------------------------------
    # STEP 8: SAVE RESULTS
    # ------------------------------------------

    print("\n[8] SAVING RESULTS")

    output_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Full classified dataset
    full_output = (
        output_dir
        / "business_category_audit.csv"
    )

    classified_data.to_csv(
        full_output,
        index=False
    )

    print("[SAVED]", full_output)

    # Unverified records
    unverified_output = (
        output_dir
        / "unverified_records.csv"
    )

    unverified.to_csv(
        unverified_output,
        index=False
    )

    print("[SAVED]", unverified_output)

    # ------------------------------------------
    # STEP 9: FINAL VALIDATION
    # ------------------------------------------

    print("\n[9] FINAL VALIDATION")

    print("Original rows:", len(data))
    print("Processed rows:", len(processed_data))
    print("Classified rows:", len(classified_data))

    if len(data) == len(classified_data):
        print("[PASS] Row count preserved.")
    else:
        print("[WARNING] Row count mismatch.")

    print(
        "Missing descriptions:",
        classified_data["is_missing_description"].sum()
    )

    print(
        "Zero-price records:",
        classified_data["is_zero_price"].sum()
    )

    print(
        "Negative quantities:",
        classified_data["is_negative_quantity"].sum()
    )

    print(
        "Extreme quantities:",
        classified_data["is_extreme_quantity"].sum()
    )

    print("\n" + "=" * 60)
    print("       AUDIT COMPLETED SUCCESSFULLY")
    print("=" * 60)


# ==============================================
# 4. ENTRY POINT
# ==============================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\n[ERROR] AUDIT FAILED")
        print(type(error).__name__, ":", error)

        raise
