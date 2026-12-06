
import pandas as pd

from src.ai.segmentation.preprocessing import validate_rfm


TEST_CASES = {
    "negative": pd.DataFrame({
        "recency": [-1],
        "frequency": [2],
        "monetary": [100],
    }),

    "missing": pd.DataFrame({
        "recency": [10],
        "frequency": [2],
        "monetary": [None],
    }),

    "nonnumeric": pd.DataFrame({
        "recency": ["abc"],
        "frequency": [2],
        "monetary": [100],
    }),

    "infinite": pd.DataFrame({
        "recency": [float("inf")],
        "frequency": [2],
        "monetary": [100],
    }),

    "valid": pd.DataFrame({
        "recency": [10],
        "frequency": [2],
        "monetary": [100],
    }),
}


def main():

    print("\nSEGMENTATION VALIDATION TEST")
    print("=" * 45)

    for test_name, test_data in TEST_CASES.items():

        try:
            result = validate_rfm(test_data)

            if test_name == "valid":
                print(f"[PASS] {test_name}: accepted")
            else:
                print(f"[FAIL] {test_name}: invalid data accepted")

        except (ValueError, TypeError) as error:

            if test_name == "valid":
                print(f"[FAIL] {test_name}: {error}")
            else:
                print(f"[PASS] {test_name}: {error}")

    print("=" * 45)


if __name__ == "__main__":
    main()
