
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions_v3.csv"
)

# Eligibility configuration
ELIGIBLE_CATEGORIES = [
    "regular_product",
    "special_product",
]

MIN_QUANTITY = 0
MIN_UNIT_PRICE = 0

# Temporal split
TEST_CUTOFF = "2010-10-22 13:27:00"

# FP-Growth configuration
MIN_SUPPORT = 0.005
MIN_CONFIDENCE = 0.20
MAX_LEN = 3

# Recommendation configuration
TOP_N = 5

# Evaluation configuration
RANDOM_SEEDS = [7, 21, 42, 100, 2026]

# Output directory
OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ai_ml"
    / "recommendation"
    / "pipeline"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
