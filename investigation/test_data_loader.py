
from pathlib import Path

from src.data_loader import (
    load_dataset,
    preview_dataset
)


def main():

    dataset_path = Path(
        "data/raw/online_retail_II.xlsx"
    )

    # Load dataset
    df = load_dataset(dataset_path)

    # Preview dataset
    preview_dataset(df)

    # Verify original data types
    print("\n[6] ORIGINAL DATA TYPES")

    print(df.dtypes)

    # Verify dataset shape
    print("\n[7] DATASET VALIDATION")

    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]:,}")

    print("\nData loader test completed.")


if __name__ == "__main__":
    main()
