# SIS - Model Data Logis

## 1. Gambaran Umum

SIS menggunakan pipeline data berbasis file. Data transaksi diproses menjadi dataset analitik, kemudian digunakan oleh layanan analitik dan AI/ML. Model ini tidak mengasumsikan penggunaan database relasional.

## 2. Sumber Data

| Dataset | Lokasi | Deskripsi |
|---|---|---|
| Data Ritel Mentah | `data/raw/Online Retail.xlsx` | Dataset transaksi asli |
| Data Transaksi Hasil Pemrosesan | `data/processed/processed_transactions_v3.csv` | Catatan pada tingkat transaksi yang dilengkapi penanda validasi dan perhitungan pendapatan |

## 3. Data Analitik Pelanggan

| Dataset | Baris | Kolom | Tujuan |
|---|---:|---:|---|
| `customer_rfm_metrics.csv` | 4.285 | 11 | Metrik RFM dan perilaku pada tingkat pelanggan |
| `customer_rfm_scored.csv` | 4.285 | 16 | Metrik RFM beserta skor R, F, M, dan skor gabungan |
| `customer_segment_assignments.csv` | 4.285 | 5 | Fitur RFM pelanggan dan cluster yang ditetapkan |
| `customer_segment_profiles.csv` | 4 | 6 | Statistik agregat untuk setiap cluster pelanggan |

## 4. Metrik RFM Pelanggan

Identifier utama: `CustomerID`.

Fitur utama untuk segmentasi:
- `recency`: jumlah hari sejak pembelian terakhir pelanggan.
- `frequency`: frekuensi pembelian.
- `monetary`: nilai moneter pelanggan.

Metrik tambahan mencakup `first_purchase_date`, `last_purchase_date`, `average_order_value`, `total_quantity`, `sales_lines`, `active_sales_days`, dan `customer_lifetime_days`.

## 5. Alur Data Segmentasi

```mermaid
flowchart TD
    RAW[Transaksi Ritel Mentah]
    PROC[Transaksi Hasil Pemrosesan]
    RFM[Metrik RFM Pelanggan]
    SCORE[Penilaian RFM]
    SEG[Segmentasi K-Means]
    ASSIGN[Penetapan Segmen Pelanggan]
    PROFILE[Profil Segmen Pelanggan]
    RAW --> PROC --> RFM
    RFM --> SCORE
    RFM --> SEG
    SEG --> ASSIGN
    SEG --> PROFILE
```

## 6. Keluaran Data Segmentasi

`Customer Segment Assignments` berisi `CustomerID`, `recency`, `frequency`, `monetary`, dan `cluster`.

`Customer Segment Profiles` berisi `cluster`, `customer_count`, `recency_median`, `frequency_median`, `monetary_median`, dan `customer_percentage`.

## 7. Catatan dan Batasan

- Model segmentasi menggunakan `recency`, `frequency`, dan `monetary` sebagai fitur masukan utama.
- Penilaian RFM merupakan keluaran analitik yang terpisah dan tidak boleh disamakan dengan penetapan cluster oleh K-Means.
- File CSV merepresentasikan dataset analitik dan keluaran model, bukan tabel database relasional.
- Hubungan antar-dataset merupakan hubungan alur asal-usul data (logical data lineage), bukan relasi foreign key yang diberlakukan oleh database.
