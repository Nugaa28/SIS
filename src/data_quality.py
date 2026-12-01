
import pandas as pd
import numpy as np


def assess_data_quality(df):
    """
    Perform basic data quality assessment.
    """

    print("\n" + "=" * 55)
    print("          SIS DATA QUALITY ASSESSMENT")
    print("=" * 55)

    # 1. Dataset dimensions
    rows, columns = df.shape

    print("\n[1] DATASET DIMENSIONS")
    print(f"Rows       : {rows:,}")
    print(f"Columns    : {columns:,}")

    # 2. Missing values
    print("\n[2] MISSING VALUES")

    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing (%)": (
            df.isnull().mean() * 100
        ).round(2)
    })

    print(
        missing[missing["Missing Count"] > 0]
        .sort_values("Missing (%)", ascending=False)
    )

    if not df.isnull().any().any():
        print("No missing values detected.")

    # 3. Duplicate records
    print("\n[3] DUPLICATE RECORDS")

    duplicate_count = df.duplicated().sum()
    duplicate_percentage = (
        duplicate_count / len(df) * 100
        if len(df) > 0 else 0
    )

    print(f"Duplicate rows : {duplicate_count:,}")
    print(f"Duplicate (%)  : {duplicate_percentage:.2f}%")

    # 4. Data types
    print("\n[4] DATA TYPES")

    dtype_report = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Unique Values": df.nunique(),
    })

    print(dtype_report)

    # 5. Constant columns
    print("\n[5] CONSTANT COLUMNS")

    constant_columns = [
        col for col in df.columns
        if df[col].nunique(dropna=False) <= 1
    ]

    if constant_columns:
        print(constant_columns)
    else:
        print("No constant columns detected.")

    # 6. Memory usage
    print("\n[6] MEMORY USAGE")

    memory_mb = (
        df.memory_usage(deep=True).sum() / (1024 ** 2)
    )

    print(f"Memory usage: {memory_mb:.2f} MB")

    # 7. Final summary
    print("\n[7] ASSESSMENT SUMMARY")

    print(f"Total rows           : {rows:,}")
    print(f"Total columns        : {columns:,}")
    print(f"Missing cells        : {df.isnull().sum().sum():,}")
    print(f"Duplicate rows       : {duplicate_count:,}")
    print(f"Constant columns     : {len(constant_columns)}")

    print("\n" + "=" * 55)

    return {
        "rows": rows,
        "columns": columns,
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(duplicate_count),
        "constant_columns": constant_columns,
        "memory_mb": round(memory_mb, 2)
    }
