
from src.data_loader import load_dataset
from src.preprocessing import preprocess_retail

from investigation.return_analysis import analyze_return_patterns

df = load_dataset("data/raw/Online Retail.xlsx")
processed = preprocess_retail(df)

result = analyze_return_patterns(processed)

print("\nRETURN ANALYSIS RESULT")
print(result)
