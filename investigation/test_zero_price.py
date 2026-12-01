
from src.data_loader import load_dataset
from src.preprocessing import preprocess_retail

from investigation.zero_price_analysis import (
    analyze_zero_price_patterns,
    investigate_zero_price_context,
    analyze_zero_price_invoices
)

df = load_dataset("data/raw/Online Retail.xlsx")
processed = preprocess_retail(df)

analyze_zero_price_patterns(processed)
investigate_zero_price_context(processed)

invoice_summary = analyze_zero_price_invoices(processed)

print("\nJumlah invoice yang dianalisis:", len(invoice_summary))
