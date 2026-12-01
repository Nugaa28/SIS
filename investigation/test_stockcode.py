
from investigation.stockcode_analysis import (
    analyze_special_stock_codes,
    classify_stockcode_patterns,
    inspect_unknown_stockcodes,
    classify_business_categories
)

from src.data_loader import load_dataset
from src.preprocessing import preprocess_retail

from investigation.stockcode_analysis import (
    analyze_special_stock_codes,
    classify_stockcode_patterns,
    inspect_unknown_stockcodes
)

df = load_dataset("data/raw/Online Retail.xlsx")
processed = preprocess_retail(df)

analyze_special_stock_codes(processed)

classified = classify_stockcode_patterns(processed)

business_classified = classify_business_categories(classified)

unknown_summary = inspect_unknown_stockcodes(classified)

print("\nSTOCKCODE INVESTIGATION RESULT")
print("Total classified rows:", len(classified))
print("Unknown StockCode:", len(unknown_summary))
