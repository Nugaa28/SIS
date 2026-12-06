
def test_business_classification_pipeline():
    from src.data_loader import load_dataset
    from src.preprocessing import preprocess_retail
    from src.business_classification import classify_business_categories
    from investigation.stockcode_analysis import classify_stockcode_patterns

    # 1. Load dataset
    df = load_dataset("data/raw/Online Retail.xlsx")

    # 2. Preprocessing
    processed = preprocess_retail(df)

    # 3. StockCode classification
    classified = classify_stockcode_patterns(processed)

    # 4. Business classification
    business_classified = classify_business_categories(classified)

    # 5. Assertions
    assert len(df) == len(business_classified)

    assert business_classified["business_category"].notna().all()

    print("\nBUSINESS CLASSIFICATION TEST")
    print("Original rows:", len(df))
    print("Processed rows:", len(processed))
    print("Classified rows:", len(business_classified))

    print("\nCategory distribution:")
    print(business_classified["business_category"].value_counts())