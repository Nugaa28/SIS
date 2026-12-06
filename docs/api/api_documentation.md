# Dokumentasi API - Sales Intelligence System

## 1. Pendahuluan

Dokumentasi ini menjelaskan REST API yang digunakan oleh Sales Intelligence System (SIS).

Backend dikembangkan menggunakan FastAPI dan menyediakan layanan untuk:
- Analisis penjualan.
- Segmentasi pelanggan.
- Rekomendasi produk.
- Sales forecasting.
- Pemeriksaan kesehatan layanan.

### Base URL

```text
http://127.0.0.1:8000
```

### Format Komunikasi

- Protokol: HTTP.
- Format request: JSON (untuk endpoint POST).
- Format response: JSON.
- Dokumentasi interaktif: `/docs`.

## 2. Ringkasan Endpoint

| No. | Method | Endpoint | Fungsi |
|---|---|---|---|
| 1 | GET | `/health` | Pemeriksaan kesehatan aplikasi |
| 2 | GET | `/api/v1/ai/health` | Pemeriksaan layanan AI |
| 3 | GET | `/api/v1/analytics/overview` | Ringkasan analisis penjualan |
| 4 | GET | `/api/v1/analytics/revenue/daily` | Pendapatan harian |
| 5 | GET | `/api/v1/analytics/revenue/monthly` | Pendapatan bulanan |
| 6 | GET | `/api/v1/analytics/sales/weekday` | Analisis penjualan berdasarkan hari |
| 7 | GET | `/api/v1/analytics/revenue/distribution` | Distribusi pendapatan |
| 8 | GET | `/api/v1/segmentation/overview` | Ringkasan model segmentasi |
| 9 | GET | `/api/v1/segmentation/profiles` | Profil setiap cluster |
| 10 | GET | `/api/v1/segmentation/distribution` | Distribusi pelanggan |
| 11 | POST | `/api/v1/ai/segmentation` | Menjalankan segmentasi pelanggan |
| 12 | GET | `/api/v1/recommendations/catalog` | Pencarian katalog produk |
| 13 | POST | `/api/v1/ai/recommendation` | Menghasilkan rekomendasi produk |
| 14 | POST | `/api/v1/ai/forecasting` | Menghasilkan prediksi pendapatan |

## 3. Pemeriksaan Kesehatan Layanan (Health Check)

### 3.1 Pemeriksaan Aplikasi

**GET** `/health`

Memeriksa status aplikasi Backend.

Contoh response:

```json
{
  "status": "healthy",
  "application": "Sales Intelligence System",
  "version": "1.0.0"
}
```

### 3.2 Pemeriksaan Layanan AI

**GET** `/api/v1/ai/health`

Memeriksa status layanan AI.

Contoh response:

```json
{
  "status": "healthy",
  "application": "SIS AI Services",
  "version": "1.0.0"
}
```

## 4. Analisis Penjualan (Sales Analytics)

Seluruh endpoint pada bagian ini menggunakan prefix:

`/api/v1/analytics`

### 4.1 Ringkasan Analisis Penjualan

**GET** `/api/v1/analytics/overview`

Mengembalikan ringkasan statistik transaksi, pendapatan, jumlah produk, pelanggan, dan kuantitas penjualan.

Response utama:
- `total_transaction_lines`
- `eligible_product_sales_lines`
- `unique_invoices`
- `unique_products`
- `unique_customers`
- `temporal_gross_revenue`
- `temporal_net_revenue`
- `temporal_net_revenue_after_bad_debt`
- `total_cancellation_value`
- `total_bad_debt_adjustment`
- `total_gross_quantity`
- `total_sales_transactions`
- `eligible_product_gross_revenue`
- `eligible_product_net_revenue`
- `product_cancellation_value`
- `product_gross_quantity`
- `product_sales_lines`
- `product_transactions`

### 4.2 Pendapatan Harian

**GET** `/api/v1/analytics/revenue/daily`

Mengembalikan data pendapatan berdasarkan tanggal.

Response:

```json
{
  "data": [
    {
      "date": "2010-12-01",
      "daily_revenue": 12500.50
    }
  ]
}
```

Nama kolom mengikuti dataset sumber.

### 4.3 Pendapatan Bulanan

**GET** `/api/v1/analytics/revenue/monthly`

Mengembalikan ringkasan pendapatan berdasarkan bulan.

Response menggunakan struktur:

```json
{
  "data": []
}
```

### 4.4 Penjualan Berdasarkan Hari

**GET** `/api/v1/analytics/sales/weekday`

Mengembalikan ringkasan aktivitas penjualan berdasarkan hari dalam satu minggu.

Response menggunakan struktur:

```json
{
  "data": []
}
```

### 4.5 Distribusi Pendapatan

**GET** `/api/v1/analytics/revenue/distribution`

Mengembalikan distribusi nilai pendapatan untuk keperluan analisis.

Response menggunakan struktur:

```json
{
  "data": []
}
```

## 5. Dasbor Segmentasi Pelanggan (Customer Segmentation Dashboard)

Prefix:

`/api/v1/segmentation`

### 5.1 Ringkasan Model Segmentasi

**GET** `/api/v1/segmentation/overview`

Mengembalikan informasi model segmentasi pelanggan.

Response meliputi:
- `model_name`
- `algorithm`
- `created_at`
- `total_customers`
- `total_clusters`
- `features`
- `model_config`
- `preprocessing_config`
- `evaluation_metrics`
- `total_revenue`
- `revenue_share_sum`

### 5.2 Profil Cluster

**GET** `/api/v1/segmentation/profiles`

Mengembalikan profil setiap cluster beserta karakteristik RFM, informasi pendapatan, dan perilaku transaksi.

Response:

```json
{
  "count": 4,
  "data": []
}
```

### 5.3 Distribusi Pelanggan

**GET** `/api/v1/segmentation/distribution`

Mengembalikan jumlah dan persentase pelanggan pada setiap cluster beserta kontribusi pendapatannya.

Response:

```json
{
  "count": 4,
  "data": [
    {
      "cluster": 0,
      "customer_count": 1391,
      "customer_percentage": 32.462077,
      "total_revenue": 402919.452,
      "revenue_percentage": 4.645462
    }
  ]
}
```

## 6. AI - Segmentasi Pelanggan

### 6.1 Menjalankan Segmentasi

**POST** `/api/v1/ai/segmentation`

Menjalankan model K-Means untuk mengelompokkan pelanggan berdasarkan fitur RFM.

Request body:

```json
{
  "customers": [
    {
      "CustomerID": "12346",
      "recency": 165,
      "frequency": 2,
      "monetary": 169.36
    },
    {
      "CustomerID": "12347",
      "recency": 3,
      "frequency": 2,
      "monetary": 1323.32
    }
  ]
}
```

Ketentuan input:
- `customers`: wajib, minimal satu pelanggan.
- `CustomerID`: opsional, berupa string, integer, atau null.
- `recency`: angka minimal 0.
- `frequency`: angka minimal 0.
- `monetary`: angka minimal 0.
- Field tambahan tidak diperbolehkan.

Response:

```json
{
  "status": "success",
  "model": "KMeans",
  "total_customers": 2,
  "segments": [
    {
      "customer_id": "12346",
      "cluster": 0,
      "recency": 165,
      "frequency": 2,
      "monetary": 169.36
    }
  ]
}
```

## 7. Rekomendasi Produk (Product Recommendation)

### 7.1 Pencarian Katalog Produk

**GET** `/api/v1/recommendations/catalog`

Mencari produk berdasarkan `StockCode` atau nama produk.

Parameter query:

| Parameter | Tipe | Ketentuan |
|---|---|---|
| `q` | String | Wajib, minimal 2 karakter |
| `limit` | Integer | Opsional, default 20, rentang 1-50 |

Contoh:

```text
/api/v1/recommendations/catalog?q=tea&limit=10
```

Response:

```json
{
  "count": 2,
  "data": [
    {
      "stock_code": "23439",
      "product_name": "HAND WARMER RED LOVE HEART"
    },
    {
      "stock_code": "22197",
      "product_name": "POPCORN HOLDER"
    }
  ]
}
```

### 7.2 Menghasilkan Rekomendasi Produk

**POST** `/api/v1/ai/recommendation`

Menghasilkan rekomendasi produk menggunakan model FP-Growth.

Request body:

```json
{
  "products": ["21846", "21934"],
  "top_n": 5
}
```

Ketentuan input:

| Parameter | Tipe | Ketentuan |
|---|---|---|
| `products` | Array string | Wajib, minimal satu kode produk |
| `top_n` | Integer | Default 5, rentang 1-20 |

Kode produk yang kosong tidak diperbolehkan. Kode produk duplikat akan dihapus dengan tetap mempertahankan urutan input.

Response:

```json
{
  "status": "success",
  "model": "FP-Growth Recommendation",
  "input_products": ["21846", "21934"],
  "recommendation_count": 1,
  "recommendations": [
    {
      "stock_code": "21935",
      "product_name": "SUKI SHOULDER BAG",
      "confidence": 0.4525,
      "lift": 27.867,
      "support": 0.00585
    }
  ]
}
```

## 8. Prediksi Penjualan (Sales Forecasting)

### 8.1 Menghasilkan Prediksi Pendapatan

**POST** `/api/v1/ai/forecasting`

Menghasilkan prediksi pendapatan penjualan menggunakan layanan forecasting.

Request body:

```json
{
  "horizon": 7
}
```

Ketentuan input:

| Parameter | Tipe | Ketentuan |
|---|---|---|
| `horizon` | Integer | Default 7 hari, minimal 1 dan maksimal 90 |

Response:

```json
{
  "status": "success",
  "model": "Forecasting Model",
  "target": "revenue",
  "horizon": 7,
  "forecast_start": "2011-01-01",
  "forecast_end": "2011-01-07",
  "forecasts": [
    {
      "date": "2011-01-01",
      "predicted_revenue": 12500.50
    }
  ]
}
```

## 9. Penanganan Kesalahan (Error Handling)

API menggunakan HTTP status code untuk menunjukkan hasil pemrosesan request.

| Status Code | Keterangan |
|---|---|
| 200 | Request berhasil |
| 400 | Input tidak valid atau kesalahan pemrosesan yang ditangani sebagai ValueError |
| 404 | Dataset atau file yang diperlukan tidak ditemukan |
| 422 | Request tidak memenuhi validasi schema |
| 500 | Terjadi kesalahan internal pada server atau layanan |

Format response error FastAPI dapat berupa:

```json
{
  "detail": "Error description"
}
```

## 10. Catatan Implementasi

- Analytics API membaca dataset hasil analisis dan agregasi dari file CSV.
- Customer Segmentation Dashboard membaca metadata model serta hasil analisis segmentasi.
- AI Segmentation, Recommendation, dan Forecasting dijalankan melalui modul integrasi AI.
- Product Catalog membaca katalog dari model recommendation yang telah dimuat.
- Endpoint forecasting tersedia pada Backend, tetapi belum menjadi fitur aktif pada Frontend.
- Endpoint AI Segmentation tersedia untuk inferensi, tetapi tidak sama dengan endpoint dasbor segmentasi.

## 11. Pengujian API

API dapat diuji melalui dokumentasi interaktif FastAPI:

`http://127.0.0.1:8000/docs`

Pengujian dapat dilakukan dengan memilih endpoint, memasukkan parameter atau request body, lalu menjalankan request melalui tombol **Try it out**.

Dokumentasi ini mengikuti implementasi API pada kode sumber SIS dan dapat diperbarui seiring perubahan sistem.
