
# Sales Intelligence System (SIS)

Sistem analisis penjualan berbasis data yang mengolah data transaksi ritel menjadi informasi bisnis melalui analisis penjualan, segmentasi pelanggan, dan rekomendasi produk.

## 1. Gambaran Umum

Sales Intelligence System (SIS) merupakan aplikasi berbasis web yang dikembangkan untuk menganalisis data transaksi ritel dan mendukung pengambilan keputusan bisnis berbasis data.

Sistem ini menggabungkan pemrosesan data, Exploratory Data Analysis (EDA), analisis statistik, dan Machine Learning untuk menghasilkan informasi mengenai kinerja penjualan, perilaku pelanggan, serta hubungan antarproduk.

## 2. Fitur Utama

### Overview Dashboard
- Menampilkan indikator utama kinerja penjualan.
- Memvisualisasikan tren pendapatan harian.
- Menyajikan ringkasan distribusi segmen pelanggan.
- Menampilkan status ketersediaan modul AI/ML.

### Sales Analytics
- Menampilkan ringkasan penjualan dan pendapatan.
- Menyajikan analisis pendapatan harian dan bulanan.
- Menganalisis aktivitas penjualan berdasarkan hari.
- Menampilkan distribusi pendapatan.

### Customer Segmentation
- Melakukan segmentasi pelanggan menggunakan algoritma K-Means.
- Menggunakan fitur Recency, Frequency, dan Monetary (RFM).
- Menampilkan distribusi pelanggan dan profil setiap cluster.
- Menyediakan hasil pengelompokan setiap pelanggan.

### Product Recommendation
- Menyediakan katalog produk yang dapat dicari.
- Memungkinkan pengguna memilih produk sebagai masukan rekomendasi.
- Menghasilkan rekomendasi produk menggunakan FP-Growth.
- Menampilkan nilai confidence, lift, dan support.

## 3. Teknologi yang Digunakan

| Komponen | Teknologi |
|---|---|
| Frontend | React, Vite, Tailwind CSS |
| Visualisasi Data | Recharts |
| Backend | Python, FastAPI |
| Pemrosesan Data | Pandas |
| Segmentasi Pelanggan | K-Means |
| Rekomendasi Produk | FP-Growth |
| Penyimpanan Data | Dataset CSV dan model artifacts |

## 4. Arsitektur Sistem

SIS menggunakan pendekatan Modular Monolith dengan aplikasi Frontend dan Backend yang terpisah.

Komponen utama sistem:

- **Frontend:** menyediakan antarmuka pengguna dan visualisasi hasil analisis.
- **Backend:** menyediakan REST API menggunakan FastAPI.
- **Data Processing:** menangani validasi transaksi, preprocessing, dan agregasi data.
- **AI/ML Services:** menjalankan proses segmentasi pelanggan dan rekomendasi produk.
- **Data Artifacts:** menyimpan dataset hasil pemrosesan, hasil analisis, dan model yang telah dilatih.

Dokumentasi arsitektur selengkapnya tersedia di `docs/architecture/system_architecture.md`.

## 5. Struktur Proyek

```text
SIS/
|-- data/
|   |-- raw/
|   |-- interim/
|   `-- processed/
|-- docs/
|   |-- architecture/
|   |-- data_model/
|   `-- requirements/
|-- frontend/
|-- investigation/
|-- models/
|-- reports/
|-- src/
|   |-- ai/
|   `-- api/
|-- tests/
|-- requirements.txt
|-- README.md
`-- main.py
```

## 6. Instalasi dan Konfigurasi

### Persyaratan
- Python 3.12 atau versi yang kompatibel.
- Node.js dan npm.
- Git.

### Menyiapkan Backend

Jalankan perintah berikut dari direktori utama proyek:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Jalankan Backend:

```powershell
python -m uvicorn src.api.main:app --reload
```

Alamat Backend API: `http://127.0.0.1:8000`

Dokumentasi API interaktif: `http://127.0.0.1:8000/docs`

### Menyiapkan Frontend

Buka terminal baru, kemudian jalankan:

```powershell
cd frontend
npm install
npm.cmd run dev
```

Aplikasi Frontend dapat diakses melalui `http://localhost:5173`.

## 7. Implementasi Machine Learning

### Customer Segmentation

- Algoritma: K-Means.
- Jumlah cluster: 4.
- Fitur masukan: Recency, Frequency, dan Monetary.
- Jumlah pelanggan: 4.285.
- Silhouette Score: sekitar 0,3291.
- Davies-Bouldin Index: sekitar 1,0181.

### Product Recommendation

- Algoritma: FP-Growth Association Rules.
- Minimum support: 0,005.
- Minimum confidence: 0,20.
- Jumlah kasus evaluasi: 3.592.
- Precision@5: sekitar 0,2180.
- Recall@5: sekitar 0,1132.
- Hit Rate@5: sekitar 0,5963.

Hasil evaluasi tersebut menggambarkan performa model pada dataset dan konfigurasi yang diuji, bukan jaminan performa pada data baru.

## 8. Dokumentasi Proyek

- [System Architecture](docs/architecture/system_architecture.md)
- [Logical Data Model](docs/data_model/logical_data_model.md)
- [Software Requirements Specification](docs/requirements/srs.md)

## 9. Status Pengembangan

| Modul | Status |
|---|---|
| Overview Dashboard | Selesai |
| Sales Analytics | Selesai |
| Customer Segmentation | Selesai |
| Product Recommendation | Selesai |
| Sales Forecasting | Direncanakan untuk integrasi Frontend |

## 10. Batasan Sistem

- Implementasi saat ini menggunakan dataset transaksi ritel yang tersedia.
- Hasil analisis bergantung pada kualitas dan cakupan data sumber.
- Sistem menggunakan penyimpanan berbasis file CSV dan model artifacts, bukan database relasional.
- Integrasi POS secara real-time dan pengelolaan inventaris otomatis belum termasuk dalam cakupan pengembangan saat ini.

## 11. Tujuan Proyek

SIS dikembangkan sebagai proyek akademik terintegrasi yang menggabungkan konsep Software Engineering, Data Analysis, dan Artificial Intelligence ke dalam aplikasi analisis bisnis ritel.
