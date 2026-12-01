from src.data_loader import load_dataset
from src.preprocessing import preprocess_retail
from src.business_classification import classify_business_categories

df = load_dataset("data/raw/Online Retail.xlsx")

processed = preprocess_retail(df)

# Klasifikasi pola StockCode harus dijalankan lebih dahulu.
from investigation.stockcode_analysis import classify_stockcode_patterns

classified = classify_stockcode_patterns(processed)

business_classified = classify_business_categories(classified)

print("\nBUSINESS CLASSIFICATION TEST")

print("Original rows:", len(df))
print("Processed rows:", len(processed))
print("Classified rows:", len(business_classified))

print("\nCategory distribution:")
print(business_classified["business_category"].value_counts())

assert len(df) == len(business_classified)
assert business_classified["business_category"].notna().all()

print("\nTEST PASSED")