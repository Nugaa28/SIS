
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PRODUCT_CATEGORIES = {"regular_product", "special_product"}

REQUIRED_COLUMNS = {
    "CustomerID",
    "InvoiceNo",
    "InvoiceDate",
    "StockCode",
    "Quantity",
    "UnitPrice",
    "business_category",
    "is_cancellation",
}


# ============================================================
# 1. PREPARE CUSTOMER DATA
# ============================================================

def prepare_customer_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menyiapkan transaksi penjualan produk yang memiliki CustomerID valid
    untuk analisis customer dan RFM.

    Data asli tidak dimodifikasi.
    """

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {sorted(missing_columns)}"
        )

    data = df.copy()

    # Normalisasi tipe data
    data["Quantity"] = pd.to_numeric(
        data["Quantity"],
        errors="coerce",
    )

    data["UnitPrice"] = pd.to_numeric(
        data["UnitPrice"],
        errors="coerce",
    )

    data["CustomerID"] = pd.to_numeric(
        data["CustomerID"],
        errors="coerce",
    )

    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"],
        errors="coerce",
    )

    data["business_category"] = (
        data["business_category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Normalisasi flag cancellation
    data["is_cancellation"] = (
        data["is_cancellation"]
        .fillna(False)
        .astype(bool)
    )

    # CustomerID harus berupa bilangan bulat positif
    valid_customer_id = (
        data["CustomerID"].notna()
        & (data["CustomerID"] > 0)
        & (data["CustomerID"] % 1 == 0)
    )

    # Filter transaksi penjualan produk yang valid
    eligible_mask = (
        data["business_category"].isin(PRODUCT_CATEGORIES)
        & (data["Quantity"] > 0)
        & (data["UnitPrice"] > 0)
        & (~data["is_cancellation"])
        & data["StockCode"].notna()
        & valid_customer_id
        & data["InvoiceDate"].notna()
        & data["InvoiceNo"].notna()
    )

    sales = data.loc[eligible_mask].copy()

    sales["CustomerID"] = sales["CustomerID"].astype("Int64")

    # Revenue pada tingkat baris transaksi
    sales["revenue"] = (
        sales["Quantity"] * sales["UnitPrice"]
    )

    return sales.reset_index(drop=True)


# ============================================================
# 2. BUILD CUSTOMER METRICS
# ============================================================

def build_customer_metrics(
    sales: pd.DataFrame,
    snapshot_date: str = "2010-12-10",
) -> pd.DataFrame:
    """
    Menghasilkan metrik customer.

    Recency   : hari sejak pembelian terakhir
    Frequency : jumlah invoice unik
    Monetary  : total revenue customer
    """

    required = {
        "CustomerID",
        "InvoiceNo",
        "InvoiceDate",
        "Quantity",
        "revenue",
    }

    missing_columns = required - set(sales.columns)

    if missing_columns:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {sorted(missing_columns)}"
        )

    data = sales.copy()

    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"],
        errors="coerce",
    )

    data = data.dropna(
        subset=["CustomerID", "InvoiceNo", "InvoiceDate"]
    )

    snapshot = pd.Timestamp(snapshot_date).normalize()

    latest_transaction = data["InvoiceDate"].max()

    if pd.isna(latest_transaction):
        raise ValueError(
            "Tidak ada transaksi valid untuk dianalisis."
        )

    if snapshot <= latest_transaction.normalize():
        raise ValueError(
            "snapshot_date harus lebih baru daripada tanggal transaksi terakhir."
        )

    # Agregasi pada tingkat customer
    customer_metrics = (
        data.groupby("CustomerID")
        .agg(
            first_purchase_date=("InvoiceDate", "min"),
            last_purchase_date=("InvoiceDate", "max"),
            frequency=("InvoiceNo", "nunique"),
            monetary=("revenue", "sum"),
            total_quantity=("Quantity", "sum"),
            sales_lines=("InvoiceNo", "size"),
            active_sales_days=(
                "InvoiceDate",
                lambda x: x.dt.normalize().nunique(),
            ),
        )
        .reset_index()
    )

    # Perhitungan Recency
    customer_metrics["recency"] = (
        snapshot
        - customer_metrics["last_purchase_date"].dt.normalize()
    ).dt.days

    # Durasi hubungan customer dengan bisnis
    customer_metrics["customer_lifetime_days"] = (
        customer_metrics["last_purchase_date"].dt.normalize()
        - customer_metrics["first_purchase_date"].dt.normalize()
    ).dt.days

    # Average Order Value
    customer_metrics["average_order_value"] = (
        customer_metrics["monetary"]
        / customer_metrics["frequency"]
    )

    return customer_metrics[
        [
            "CustomerID",
            "first_purchase_date",
            "last_purchase_date",
            "recency",
            "frequency",
            "monetary",
            "average_order_value",
            "total_quantity",
            "sales_lines",
            "active_sales_days",
            "customer_lifetime_days",
        ]
    ].sort_values(
        "CustomerID"
    ).reset_index(drop=True)


# ============================================================
# 3. CUSTOMER DISTRIBUTION ANALYSIS
# ============================================================

def analyze_customer_distribution(
    customer_metrics: pd.DataFrame,
) -> dict:
    """
    Menghasilkan statistik distribusi customer.

    Tidak menyimpan file secara langsung.
    Penyimpanan dilakukan oleh investigation script.
    """

    metrics = [
        "recency",
        "frequency",
        "monetary",
        "average_order_value",
        "total_quantity",
        "sales_lines",
        "active_sales_days",
        "customer_lifetime_days",
    ]

    missing_columns = set(metrics) - set(customer_metrics.columns)

    if missing_columns:
        raise ValueError(
            f"Kolom metrik tidak ditemukan: {sorted(missing_columns)}"
        )

    summary = (
        customer_metrics[metrics]
        .describe()
        .T
        .reset_index()
        .rename(columns={"index": "metric"})
    )

    frequency_distribution = (
        customer_metrics["frequency"]
        .value_counts()
        .sort_index()
        .rename_axis("frequency")
        .reset_index(name="customer_count")
    )

    return {
        "summary": summary,
        "frequency_distribution": frequency_distribution,
    }


# ============================================================
# 4. CUSTOMER REVENUE CONCENTRATION
# ============================================================

def analyze_customer_concentration(
    customer_metrics: pd.DataFrame,
) -> dict:
    """
    Menganalisis konsentrasi revenue berdasarkan customer.

    Menghasilkan ranking customer dan tabel Pareto.
    """

    required = {"CustomerID", "monetary"}

    missing_columns = required - set(customer_metrics.columns)

    if missing_columns:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {sorted(missing_columns)}"
        )

    ranking = (
        customer_metrics[["CustomerID", "monetary"]]
        .sort_values("monetary", ascending=False)
        .reset_index(drop=True)
        .copy()
    )

    if ranking.empty:
        raise ValueError(
            "Tidak ada data customer untuk analisis konsentrasi."
        )

    total_revenue = ranking["monetary"].sum()

    if total_revenue <= 0:
        raise ValueError(
            "Total monetary harus lebih besar dari nol."
        )

    ranking["revenue_share"] = (
        ranking["monetary"] / total_revenue
    )

    ranking["cumulative_revenue_share"] = (
        ranking["revenue_share"].cumsum()
    )

    ranking["customer_rank"] = ranking.index + 1

    thresholds = [10, 20, 50, 80]
    concentration_rows = []

    for threshold in thresholds:
        target = threshold / 100

        crossing = ranking[
            ranking["cumulative_revenue_share"] >= target
        ]

        if crossing.empty:
            customer_count = len(ranking)
            actual_share = ranking[
                "cumulative_revenue_share"
            ].iloc[-1]
        else:
            first_crossing = crossing.iloc[0]

            customer_count = int(
                first_crossing["customer_rank"]
            )

            actual_share = float(
                first_crossing["cumulative_revenue_share"]
            )

        concentration_rows.append(
            {
                "revenue_target_percent": threshold,
                "customer_count": customer_count,
                "customer_percentage": (
                    customer_count / len(ranking) * 100
                ),
                "actual_cumulative_revenue_share": (
                    actual_share * 100
                ),
            }
        )

    concentration = pd.DataFrame(concentration_rows)

    return {
        "ranking": ranking,
        "concentration": concentration,
    }


# ============================================================
# 5. RFM SCORING
# ============================================================

def build_rfm_segments(
    customer_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Memberikan skor RFM relatif menggunakan percentile rank.

    Skor:
    - Recency: semakin rendah recency, semakin tinggi skor.
    - Frequency: semakin tinggi frequency, semakin tinggi skor.
    - Monetary: semakin tinggi monetary, semakin tinggi skor.

    Skor berada pada rentang 1-5.
    Skor bersifat relatif terhadap populasi dataset.
    """

    required = {
        "CustomerID",
        "recency",
        "frequency",
        "monetary",
    }

    missing_columns = required - set(customer_metrics.columns)

    if missing_columns:
        raise ValueError(
            f"Kolom RFM tidak ditemukan: {sorted(missing_columns)}"
        )

    result = customer_metrics.copy()

    if result.empty:
        raise ValueError("Data customer kosong.")

    # Pastikan seluruh metrik numerik
    for column in ["recency", "frequency", "monetary"]:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    if result[
        ["recency", "frequency", "monetary"]
    ].isna().any().any():
        raise ValueError(
            "Terdapat nilai kosong atau non-numerik pada metrik RFM."
        )

    if not np.isfinite(
        result[
            ["recency", "frequency", "monetary"]
        ].to_numpy()
    ).all():
        raise ValueError(
            "Terdapat nilai infinite pada metrik RFM."
        )

    if (result["recency"] < 0).any():
        raise ValueError(
            "Recency tidak boleh bernilai negatif."
        )

    if (result["frequency"] <= 0).any():
        raise ValueError(
            "Frequency harus lebih besar dari nol."
        )

    if (result["monetary"] <= 0).any():
        raise ValueError(
            "Monetary harus lebih besar dari nol."
        )

    # --------------------------------------------------------
    # PERCENTILE RANK
    # --------------------------------------------------------

    recency_rank = result["recency"].rank(
        ascending=True,
        method="average",
        pct=True,
    )

    frequency_rank = result["frequency"].rank(
        ascending=True,
        method="average",
        pct=True,
    )

    monetary_rank = result["monetary"].rank(
        ascending=True,
        method="average",
        pct=True,
    )

    # --------------------------------------------------------
    # RFM SCORING
    # --------------------------------------------------------

    # Recency: nilai lebih rendah mendapatkan skor lebih tinggi
    result["R_score"] = np.ceil(
        (1 - recency_rank) * 5
    ).clip(1, 5).astype(int)

    # Frequency: nilai lebih tinggi mendapatkan skor lebih tinggi
    result["F_score"] = np.ceil(
        frequency_rank * 5
    ).clip(1, 5).astype(int)

    # Monetary: nilai lebih tinggi mendapatkan skor lebih tinggi
    result["M_score"] = np.ceil(
        monetary_rank * 5
    ).clip(1, 5).astype(int)

    # --------------------------------------------------------
    # COMBINED RFM SCORE
    # --------------------------------------------------------

    result["RFM_score"] = (
        result["R_score"].astype(str)
        + result["F_score"].astype(str)
        + result["M_score"].astype(str)
    )

    result["RFM_total_score"] = (
        result["R_score"]
        + result["F_score"]
        + result["M_score"]
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    for column in ["R_score", "F_score", "M_score"]:
        if not result[column].between(1, 5).all():
            raise ValueError(
                f"Skor {column} berada di luar rentang 1-5."
            )

    return result.sort_values(
        ["RFM_total_score", "monetary"],
        ascending=[False, False],
    ).reset_index(drop=True)
