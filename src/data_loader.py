
from pathlib import Path
import pandas as pd


SUPPORTED_FORMATS = [".csv", ".xlsx", ".xls", ".parquet"]


def load_dataset(file_path, sheet_name=0):
    """
    Load dataset from CSV, Excel, or Parquet.
    """

    file_path = Path(file_path)

    # Check file existence
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {file_path}"
        )

    # Check supported format
    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Format tidak didukung: {extension}"
        )

    # Load dataset
    try:
        if extension == ".csv":
            df = pd.read_csv(
                file_path,
                sep=None,
                engine="python",
                encoding="utf-8-sig"
            )

        elif extension in [".xlsx", ".xls"]:
            df = pd.read_excel(
                file_path,
                sheet_name=sheet_name
            )

        elif extension == ".parquet":
            df = pd.read_parquet(file_path)

        print(f"Dataset berhasil dimuat: {file_path.name}")
        print(f"Jumlah baris: {df.shape[0]:,}")
        print(f"Jumlah kolom: {df.shape[1]:,}")

        return df

    except Exception as error:
        raise RuntimeError(
            f"Gagal membaca dataset: {error}"
        ) from error


def preview_dataset(df):
    """
    Display basic dataset information.
    """

    print("\n========== DATASET PREVIEW ==========")

    print("\n[1] HEAD")
    print(df.head())

    print("\n[2] DATA TYPES")
    print(df.dtypes)

    print("\n[3] DATASET INFORMATION")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]:,}")

    print("\n[4] BASIC STATISTICS")
    print(df.describe(include="all").T)

    print("\n=====================================")
