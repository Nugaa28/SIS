# Spesifikasi Kebutuhan Perangkat Lunak (Software Requirements Specification/SRS)

## 1. Pendahuluan

### 1.1 Tujuan

Dokumen ini menetapkan kebutuhan fungsional dan nonfungsional Sales Intelligence System (SIS). Dokumen ini digunakan sebagai acuan dalam pengembangan, pengujian, dan evaluasi sistem.

### 1.2 Ruang Lingkup Sistem

SIS merupakan aplikasi analisis penjualan ritel berbasis web yang memproses data transaksi ritel dan menyediakan wawasan analitik melalui analisis penjualan, segmentasi pelanggan, serta rekomendasi produk.

### 1.3 Pengguna yang Dituju

- **Pengguna bisnis:** meninjau kinerja penjualan dan wawasan pelanggan.
- **Administrator atau operator sistem:** mengelola eksekusi aplikasi serta dataset dan model artifacts.
- **Evaluator proyek:** meninjau keluaran analitik dan kapabilitas sistem.

## 2. Deskripsi Umum

### 2.1 Perspektif Produk

SIS menggunakan arsitektur modular yang terdiri atas Frontend React, Backend FastAPI, modul pemrosesan data, dan layanan AI/ML. Dataset analitik dan model artifacts disimpan dalam bentuk file.

### 2.2 Modul Utama Sistem

- Dasbor Utama (Overview Dashboard)
- Analisis Penjualan (Sales Analytics)
- Segmentasi Pelanggan (Customer Segmentation)
- Rekomendasi Produk (Product Recommendation)
- Integrasi Backend API dan AI/ML

### 2.3 Lingkungan Operasional

- Frontend: React dan Vite
- Backend: Python dan FastAPI
- Pemrosesan data: Python
- Machine Learning: K-Means dan FP-Growth
- Lingkungan pengembangan: Windows dan Python virtual environment

## 3. Kebutuhan Fungsional

### FR-01: Dasbor Utama (Overview Dashboard)

- Sistem harus menampilkan indikator utama kinerja penjualan.
- Sistem harus menampilkan tren pendapatan harian.
- Sistem harus menampilkan ringkasan segmen pelanggan.
- Sistem harus menampilkan status ketersediaan modul AI/ML.

### FR-02: Analisis Penjualan (Sales Analytics)

- Sistem harus menyediakan metrik ringkasan penjualan.
- Sistem harus menampilkan ringkasan pendapatan harian dan bulanan.
- Sistem harus menampilkan aktivitas penjualan berdasarkan hari dalam minggu.
- Sistem harus menyediakan analisis distribusi pendapatan.

### FR-03: Segmentasi Pelanggan (Customer Segmentation)

- Sistem harus menggunakan fitur recency, frequency, dan monetary pelanggan untuk proses segmentasi.
- Sistem harus menetapkan pelanggan ke dalam cluster menggunakan model K-Means yang telah dilatih.
- Sistem harus menampilkan jumlah dan persentase pelanggan pada setiap cluster.
- Sistem harus menampilkan profil RFM pada tingkat cluster.

### FR-04: Rekomendasi Produk (Product Recommendation)

- Sistem harus menyediakan katalog produk yang dapat dicari.
- Sistem harus memungkinkan pengguna memilih produk sebagai masukan rekomendasi.
- Sistem harus menghasilkan rekomendasi produk menggunakan model FP-Growth.
- Sistem harus menampilkan nilai confidence, lift, dan support dari rekomendasi.

### FR-05: Backend API

- Backend harus menyediakan endpoint API untuk analitik, segmentasi, dan rekomendasi.
- Backend harus mengembalikan respons terstruktur terhadap permintaan Frontend.
- Backend harus menyediakan endpoint health check.

## 4. Kebutuhan Nonfungsional

### NFR-01: Kemudahan Penggunaan (Usability)

Frontend harus menyediakan modul yang mudah dinavigasi dan visualisasi yang mudah dibaca.

### NFR-02: Kinerja (Performance)

Aplikasi harus memproses permintaan Frontend melalui endpoint Backend API dan memberikan respons tanpa mengharuskan Frontend mengakses file model secara langsung.

### NFR-03: Modularitas (Modularity)

Sistem harus memisahkan komponen Frontend, router Backend API, modul pemrosesan data, dan layanan AI/ML.

### NFR-04: Kemudahan Pemeliharaan (Maintainability)

Fungsi analitik dan Machine Learning inti harus diorganisasikan ke dalam modul terpisah untuk mendukung pemeliharaan dan pengujian.

### NFR-05: Integritas Data (Data Integrity)

Keluaran analitik harus berasal dari data transaksi yang telah diproses dan dataset yang telah divalidasi. Metrik pendapatan harus mempertahankan cakupan perhitungan yang telah ditetapkan.

## 5. Kebutuhan Antarmuka Eksternal

### 5.1 Antarmuka Pengguna

Sistem harus menyediakan antarmuka berbasis web yang mencakup navigasi dasbor, kartu KPI, grafik, ringkasan segmen pelanggan, dan kontrol rekomendasi produk.

### 5.2 Antarmuka Perangkat Lunak

- Frontend berkomunikasi dengan Backend melalui permintaan HTTP API.
- Layanan Backend menggunakan dataset hasil pemrosesan dan model artifacts yang telah disimpan.
- Layanan AI/ML diakses melalui modul integrasi Backend.

## 6. Batasan dan Asumsi

- Implementasi saat ini menggunakan dataset dan model artifacts berbasis file.
- Hasil analitik yang tersedia bergantung pada dataset ritel yang diberikan.
- Segmentasi pelanggan menggunakan model K-Means terlatih dengan tiga fitur RFM.
- Rekomendasi produk menggunakan model association rules berbasis FP-Growth.
- Sales forecasting belum tersedia sebagai fitur aktif pada Frontend dan masih direncanakan.

## 7. Di Luar Cakupan

- Integrasi real-time dengan sistem point-of-sale (POS) ritel.
- Pengelolaan inventaris secara otomatis.
- Autentikasi pengguna dan pengaturan hak akses berbasis peran, kecuali diterapkan pada tahap pengembangan berikutnya.
- Deployment produksi dan infrastruktur cloud, kecuali diterapkan secara terpisah.

## 8. Kriteria Penerimaan

- Dasbor utama berhasil mengambil dan menampilkan data API yang dibutuhkan.
- Analisis penjualan menampilkan ringkasan pendapatan dan transaksi yang tersedia.
- Segmentasi pelanggan menampilkan empat cluster pelanggan yang dihasilkan.
- Rekomendasi produk menerima produk yang dipilih dari katalog dan mengembalikan hasil rekomendasi.
- Endpoint Backend API memberikan respons yang berhasil untuk fitur aplikasi yang didukung.

## 9. Status Dokumen

SRS ini menjelaskan cakupan SIS yang telah diimplementasikan saat ini. Kapabilitas yang masih direncanakan atau akan dikembangkan pada masa mendatang dibedakan secara eksplisit dari fitur yang telah aktif.
