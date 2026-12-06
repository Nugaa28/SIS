
from pathlib import Path
import pandas as pd


# =====================================================
# 1. CONFIGURATION
# =====================================================

SUPPORTED_FORMATS = [
    ".csv",
    ".xlsx",
    ".xls",
    ".parquet"
]


# =====================================================
# 2. COLUMN NORMALIZATION
# =====================================================

def normalize_columns(df):
    """
    Normalize column names across supported retail datasets.

    This function:
    - Removes unnecessary whitespace.
    - Normalizes column name capitalization.
    - Maps alternative column names to canonical names.
    - Detects duplicate columns after normalization.
    """

    df = df.copy()

    # Remove leading and trailing whitespace
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # Alternative column names
    column_mapping = {
        "invoice": "InvoiceNo",
        "invoiceno": "InvoiceNo",

        "stockcode": "StockCode",
        "stock code": "StockCode",

        "description": "Description",

        "quantity": "Quantity",

        "invoicedate": "InvoiceDate",
        "invoice date": "InvoiceDate",

        "price": "UnitPrice",
        "unitprice": "UnitPrice",
        "unit price": "UnitPrice",

        "customer id": "CustomerID",
        "customerid": "CustomerID",

        "country": "Country"
    }

    # Normalize column names using lowercase mapping
    normalized_columns = []

    for column in df.columns:

        normalized_name = column.lower()

        canonical_name = column_mapping.get(
            normalized_name,
            column
        )

        normalized_columns.append(
            canonical_name
        )

    df.columns = normalized_columns

    # Check duplicate columns after normalization
    duplicated_columns = df.columns[
        df.columns.duplicated()
    ].tolist()

    if duplicated_columns:

        raise ValueError(
            "Duplicate columns detected after normalization: "
            f"{duplicated_columns}"
        )

    return df


# =====================================================
# 3. CSV LOADER
# =====================================================

def load_csv(file_path):
    """
    Load CSV with automatic separator detection
    and encoding fallback.
    """

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1"
    ]

    last_error = None

    for encoding in encodings:

        try:

            df = pd.read_csv(
                file_path,
                sep=None,
                engine="python",
                encoding=encoding
            )

            return df

        except UnicodeDecodeError as error:

            last_error = error

    raise ValueError(
        "Unable to decode CSV using supported encodings."
    ) from last_error


# =====================================================
# 4. MAIN DATASET LOADER
# =====================================================

def load_dataset(file_path, sheet_name=0):
    """
    Load dataset from CSV, Excel, or Parquet.

    Supported formats:
    - CSV
    - XLSX
    - XLS
    - Parquet

    Column names are normalized automatically.
    """

    file_path = Path(file_path)

    # -------------------------------------------------
    # Check file existence
    # -------------------------------------------------

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {file_path}"
        )

    if not file_path.is_file():

        raise ValueError(
            f"Path bukan file: {file_path}"
        )

    # -------------------------------------------------
    # Check supported format
    # -------------------------------------------------

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:

        raise ValueError(
            f"Format tidak didukung: {extension}. "
            f"Supported formats: {SUPPORTED_FORMATS}"
        )

    # -------------------------------------------------
    # Load dataset
    # -------------------------------------------------

    try:

        if extension == ".csv":

            df = load_csv(file_path)

        elif extension in [".xlsx", ".xls"]:

            df = pd.read_excel(
                file_path,
                sheet_name=sheet_name
            )

        elif extension == ".parquet":

            df = pd.read_parquet(
                file_path
            )

    except Exception as error:

        raise RuntimeError(
            f"Gagal membaca dataset '{file_path.name}': "
            f"{type(error).__name__}: {error}"
        ) from error

    # -------------------------------------------------
    # Validate loaded object
    # -------------------------------------------------

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Dataset harus menghasilkan satu DataFrame. "
            "Periksa parameter sheet_name."
        )

    if df.empty:

        raise ValueError(
            f"Dataset kosong: {file_path.name}"
        )

    # -------------------------------------------------
    # Normalize columns
    # -------------------------------------------------

    try:

        df = normalize_columns(df)

    except ValueError:

        raise

    # -------------------------------------------------
    # Display loading summary
    # -------------------------------------------------

    print("\n" + "=" * 50)
    print("       SIS DATA LOADER")
    print("=" * 50)

    print(
        f"Dataset name : {file_path.name}"
    )

    print(
        f"File format  : {extension}"
    )

    print(
        f"Total rows   : {df.shape[0]:,}"
    )

    print(
        f"Total columns: {df.shape[1]:,}"
    )

    print("\nNORMALIZED COLUMNS")

    for column in df.columns:

        print(f"- {column}")

    print("\n" + "=" * 50)

    return df


# =====================================================
# 5. DATASET PREVIEW
# =====================================================

def preview_dataset(df):
    """
    Display basic dataset information.
    """

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Input harus berupa pandas DataFrame."
        )

    print("\n" + "=" * 50)
    print("       SIS DATASET PREVIEW")
    print("=" * 50)

    # -------------------------------------------------
    # Dataset preview
    # -------------------------------------------------

    print("\n[1] HEAD")

    print(
        df.head()
    )

    # -------------------------------------------------
    # Data types
    # -------------------------------------------------

    print("\n[2] DATA TYPES")

    print(
        df.dtypes
    )

    # -------------------------------------------------
    # Dataset information
    # -------------------------------------------------

    print("\n[3] DATASET INFORMATION")

    print(
        f"Rows    : {df.shape[0]:,}"
    )

    print(
        f"Columns : {df.shape[1]:,}"
    )

    print(
        f"Memory  : {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
    )

    # -------------------------------------------------
    # Missing values
    # -------------------------------------------------

    print("\n[4] MISSING VALUES")

    missing_values = (
        df.isna()
        .sum()
        .sort_values(ascending=False)
    )

    print(
        missing_values[
            missing_values > 0
        ]
    )

    # -------------------------------------------------
    # Basic statistics
    # -------------------------------------------------

    print("\n[5] BASIC STATISTICS")

    print(
        df.describe(
            include="all"
        ).T
    )

    print("\n" + "=" * 50)
