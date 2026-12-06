
from src.data_loader import load_dataset
from src.preprocessing import (
    preprocess_retail,
    classify_stockcode_patterns
)
from src.business_classification import classify_business_categories
from src.transaction_analysis import analyze_transactions


DATASET_PATH = "data/raw/online_retail_II.xlsx"


def main():
    print("\nLoading dataset...")
    df = load_dataset(DATASET_PATH)

    original_rows = len(df)

    print("\nPreprocessing dataset...")
    df = preprocess_retail(df)

    print("\nClassifying StockCode patterns...")
    df = classify_stockcode_patterns(df)

    print("\nClassifying business categories...")
    df = classify_business_categories(df)

    print("\nRunning transaction analysis...")
    results = analyze_transactions(df)

    print("\nChecking row preservation...")

    category_summary = results["business_category_summary"]
    analyzed_rows = category_summary["line_count"].sum()

    print(f"Original rows : {original_rows:,}")
    print(f"Analyzed rows : {analyzed_rows:,}")

    if original_rows == analyzed_rows:
        print("[PASS] All rows accounted for.")
    else:
        print("[FAIL] Row count mismatch!")

    print("\nTransaction analysis audit completed.")


if __name__ == "__main__":
    main()
