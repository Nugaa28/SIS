from pathlib import Path

from src.config import DATASET_CONFIG
from src.preprocessing import run_preprocessing
from src.data_loader import load_dataset, preview_dataset
from src.data_quality import assess_data_quality
from src.business_classification import classify_business_categories

from src.transaction_analysis import analyze_transactions
from src.product_analysis import analyze_products
from src.temporal_analysis import analyze_temporal
from src.feature_engineering import assess_feature_readiness
from src.report_generator import (
    save_json_report,
    save_text_report
)

from investigation.return_analysis import analyze_return_patterns

from investigation.zero_price_analysis import (
    analyze_zero_price_patterns,
    investigate_zero_price_context,
    analyze_zero_price_invoices
)

from investigation.stockcode_analysis import (
    classify_stockcode_patterns
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"


def get_column(key, df):
    """Return configured column if it exists."""

    column = DATASET_CONFIG.get(key)

    if column and column in df.columns:
        return column

    return None


def main():

    print("\n" + "=" * 60)
    print("       SIS DATASET INVESTIGATION SYSTEM")
    print("=" * 60)

    # 1. Find datasets
    supported_formats = [".csv", ".xlsx", ".xls", ".parquet"]

    dataset_files = sorted([
        file for file in DATA_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in supported_formats
    ])

    if not dataset_files:
        print("\nNo dataset found in data/raw.")
        print("Please place your candidate dataset there.")
        return

    print("\nAVAILABLE DATASETS")

    for i, file in enumerate(dataset_files, 1):
        print(f"{i}. {file.name}")

    try:
        choice = int(input("\nSelect dataset number: "))

        if not 1 <= choice <= len(dataset_files):
            print("Invalid selection.")
            return

    except ValueError:
        print("Please enter a valid number.")
        return

    selected_file = dataset_files[choice - 1]

    # 2. Load dataset
    print("\n[STAGE 1] DATASET LOADING")

    df = load_dataset(selected_file)

    # 3. Dataset preview
    print("\n[STAGE 2] DATASET PREVIEW")

    preview_dataset(df)

    # 4. Initialize report
    report = {
        "dataset": selected_file.name,
        "dataset_shape": {
            "rows": len(df),
            "columns": len(df.columns)
        }
    }

    # 5. Data quality
    print("\n[STAGE 3] DATA QUALITY")

    report["data_quality"] = assess_data_quality(df)

    # 6. DATA PREPROCESSING

    print("\n[STAGE 4] DATA PREPROCESSING")

    preprocessing_results = run_preprocessing(df)

    processed_data = preprocessing_results[
        "processed_data"
    ]

    daily_data = preprocessing_results[
        "daily_data"
    ]

    report["preprocessing_diagnostics"] = (
        preprocessing_results["diagnostics"]
    )

    # 7. BUSINESS CLASSIFICATION

    print("\n[STAGE 5] BUSINESS CLASSIFICATION")

    pattern_classified = classify_stockcode_patterns(
        processed_data
    )

    processed_data = classify_business_categories(
        pattern_classified
    )

    report["business_classification"] = (
        processed_data["business_category"]
        .value_counts()
        .to_dict()
    )

        # 8. SAVE PROCESSED DATA

    print("\n[STAGE 6] SAVING PROCESSED DATA")

    processed_dir = BASE_DIR / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    processed_data.to_csv(
        processed_dir / "processed_transactions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    daily_data.to_csv(
        processed_dir / "daily_sales.csv",
        index=True,
        index_label="date",
        encoding="utf-8-sig"
    )

    print("Transaction data saved.")
    print("Daily sales data saved.")
    print(f"Output location: {processed_dir}")


    # 9. ZERO-PRICE INVESTIGATION

    print("\n[STAGE 6] ZERO-PRICE INVESTIGATION")

    analyze_zero_price_patterns(processed_data)

    investigate_zero_price_context(processed_data)

    zero_price_invoice_summary = analyze_zero_price_invoices(
        processed_data
    )

    print(
        "\nZero-price invoices analyzed:",
        len(zero_price_invoice_summary)
    )


    print("Transaction data saved.")
    print("Daily sales data saved.")
    print(f"Output location: {processed_dir}")

    # 10. RETURN PATTERN INVESTIGATION

    print("\n[STAGE 7] RETURN PATTERN INVESTIGATION")

    return_summary = analyze_return_patterns(processed_data)

    report["return_analysis"] = return_summary

    # 11. Column mapping
    date_col = get_column("date_col", df)
    product_col = get_column("product_col", df)
    quantity_col = get_column("quantity_col", df)
    price_col = get_column("price_col", df)
    revenue_col = get_column("revenue_col", df)
    transaction_col = get_column("transaction_col", df)

    print("\n[STAGE 4] COLUMN MAPPING")

    for key, value in DATASET_CONFIG.items():
        actual = get_column(key, df)
        print(f"{key}: {actual if actual else 'NOT AVAILABLE'}")

    # 12. Transaction analysis
    print("\n[STAGE 5] TRANSACTION ANALYSIS")

    if any([quantity_col, price_col, transaction_col]):

        report["transaction_analysis"] = analyze_transactions(
            df,
            quantity_col=quantity_col,
            price_col=price_col,
            transaction_col=transaction_col
        )

    else:
        print("Skipped: Required transaction columns unavailable.")

    # 13. Product analysis
    print("\n[STAGE 7] PRODUCT ANALYSIS")

    if product_col:

        report["product_analysis"] = analyze_products(
            df,
            product_col=product_col,
            quantity_col=quantity_col,
            revenue_col=revenue_col,
            price_col=price_col
        )

    else:
        print("Skipped: Product column unavailable.")

    # 14. Temporal analysis
    print("\n[STAGE 8] TEMPORAL ANALYSIS")

    if date_col:

        report["temporal_analysis"] = analyze_temporal(
            df,
            date_col=date_col,
            quantity_col=quantity_col,
            revenue_col=revenue_col
        )

    else:
        print("Skipped: Date column unavailable.")

    # 15. Feature readiness
    print("\n[STAGE 9] FEATURE ENGINEERING READINESS")

    target_col = revenue_col or quantity_col

    if date_col and target_col:

        report["feature_readiness"] = assess_feature_readiness(
            df,
            date_col=date_col,
            target_col=target_col,
            group_col=product_col
        )

    else:
        print("Skipped: Date or numerical target unavailable.")

    # 16. Report generation
    print("\n[STAGE 10] REPORT GENERATION")

    report_name = selected_file.stem

    save_json_report(
        report,
        filename=f"{report_name}_assessment.json"
    )

    save_text_report(
        report,
        filename=f"{report_name}_assessment.txt"
    )

    # 17. Completion
    print("\n" + "=" * 60)
    print("       SIS INVESTIGATION COMPLETED")
    print("=" * 60)

    print(f"Dataset: {selected_file.name}")
    print("Reports generated successfully.")
    print(f"Output directory: {BASE_DIR / 'reports'}")


if __name__ == "__main__":
    main()
