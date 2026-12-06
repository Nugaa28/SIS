# SIS - Arsitektur Sistem

## 1. Gambaran Umum Sistem

Sales Intelligence System (SIS) merupakan aplikasi analisis ritel berbasis web yang dibangun menggunakan arsitektur modular. Sistem ini menggabungkan pemrosesan data transaksi, layanan analitik, dan model Machine Learning untuk menyediakan wawasan penjualan, segmentasi pelanggan, serta rekomendasi produk.

## 2. Teknologi yang Digunakan

| Lapisan | Teknologi |
|---|---|
| Frontend | React, Vite, Tailwind CSS, Recharts |
| Backend | Python, FastAPI |
| Pemrosesan Data | Python, Pandas |
| Segmentasi Pelanggan | K-Means |
| Rekomendasi Produk | FP-Growth |
| Penyimpanan Data | Dataset CSV dan model artifacts yang diserialisasi |

## 3. Diagram Arsitektur Sistem

```mermaid
flowchart TB
    U[Pengguna Bisnis]
    subgraph FE[Frontend - React]
        O[Dasbor Utama]
        S[Analisis Penjualan]
        C[Segmentasi Pelanggan]
        R[Rekomendasi Produk]
    end
    subgraph BE[Backend - FastAPI]
        API[REST API]
        A[Router Analitik]
        SG[Router Segmentasi]
        RC[Router Rekomendasi]
        INT[Integrasi AI]
    end
    subgraph SERVICES[Layanan Data dan AI]
        DP[Modul Pemrosesan Data]
        KM[Layanan K-Means]
        FP[Layanan FP-Growth]
        DS[(Dataset CSV Hasil Pemrosesan)]
        MA[(Model Artifacts)]
    end
    U --> FE
    FE --> API
    API --> A
    API --> SG
    API --> RC
    A --> DS
    SG --> INT
    RC --> INT
    INT --> KM
    INT --> FP
    DP --> DS
    KM --> MA
    FP --> MA
```

## 4. Alur Pemrosesan Data

```mermaid
flowchart TD
    RAW[Dataset Transaksi Ritel Mentah]
    PRE[Validasi dan Prapemrosesan Data]
    PROC[Dataset Transaksi Hasil Pemrosesan]
    EDA[Analisis Data Eksploratif]
    RFM[Metrik RFM Pelanggan]
    SCORE[Penilaian RFM]
    SEG[Segmentasi Pelanggan K-Means]
    ASSIGN[Penetapan Segmen Pelanggan]
    PROFILE[Profil Segmen Pelanggan]
    BASKET[Persiapan Keranjang Transaksi]
    FPG[Model Rekomendasi FP-Growth]
    CATALOG[Katalog Produk]
    ANALYTICS[Hasil Analisis Penjualan]
    DASH[Dasbor Frontend]
    RECO[Rekomendasi Produk]
    RAW --> PRE --> PROC
    PROC --> EDA
    PROC --> RFM --> SCORE
    RFM --> SEG
    SEG --> ASSIGN
    SEG --> PROFILE
    PROC --> BASKET --> FPG
    PROC --> CATALOG
    PROC --> ANALYTICS
    ANALYTICS --> DASH
    ASSIGN --> DASH
    PROFILE --> DASH
    CATALOG --> DASH
    FPG --> RECO --> DASH
```

## 5. Komponen Frontend

- **Dasbor Utama (Overview):** merangkum kinerja penjualan dan status modul AI/ML.
- **Analisis Penjualan (Sales Analytics):** menyajikan tren pendapatan, ringkasan transaksi, dan distribusi penjualan.
- **Segmentasi Pelanggan (Customer Segmentation):** menyajikan distribusi cluster pelanggan dan profil RFM.
- **Rekomendasi Produk (Product Recommendation):** memungkinkan pengguna memilih produk dan menampilkan rekomendasi yang dihasilkan FP-Growth.

## 6. Komponen Backend

- **Analytics API:** menyediakan metrik penjualan agregat dan ringkasan pendapatan.
- **Customer Segmentation API:** menyediakan profil cluster, distribusi pelanggan, dan ringkasan model.
- **Recommendation API:** menyediakan pencarian katalog produk dan inferensi rekomendasi.
- **AI Integration:** menghubungkan permintaan dari Backend dengan layanan Machine Learning yang sesuai.

## 7. Catatan Arsitektur

- SIS menerapkan pendekatan Modular Monolith. Frontend dan Backend merupakan aplikasi terpisah, sedangkan kapabilitas Backend diorganisasikan ke dalam beberapa modul.
- Pertukaran data antara Frontend dan Backend menggunakan permintaan HTTP API.
- Dataset analitik dan model yang telah dilatih disimpan dalam bentuk file.
- Frontend saat ini menyediakan fitur analitik, segmentasi, dan rekomendasi.
- Forecasting telah tersedia dalam basis kode Backend, tetapi belum menjadi fitur aktif pada Frontend.

## 8. Cakupan Arsitektur

Dokumen ini menjelaskan implementasi sistem saat ini. Arsitektur tersebut tidak menyatakan adanya database relasional, microservices terdistribusi, integrasi POS secara real-time, ataupun deployment ke lingkungan produksi.
