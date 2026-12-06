# Laporan Pengujian dan Penjaminan Kualitas (Testing & Quality Assurance Report)
## Sales Intelligence System (SIS)

## 1. Pendahuluan

Dokumen ini menjelaskan proses pengujian dan evaluasi kualitas Sales Intelligence System (SIS).

Pengujian dilakukan untuk memastikan bahwa komponen Backend, Frontend, serta layanan analisis dan AI/ML dapat berjalan sesuai fungsi yang direncanakan.

## 2. Ruang Lingkup Pengujian

Pengujian mencakup:

1. Pemeriksaan struktur dan proses pembangunan Frontend.
2. Pengujian seluruh endpoint Backend.
3. Pengujian integrasi Frontend dan Backend.
4. Validasi hasil analisis data.
5. Pengujian layanan AI/ML.
6. Pengujian validasi input API.
7. Pemeriksaan awal performa aplikasi.

## 3. Lingkungan Pengujian

| Komponen | Teknologi |
|---|---|
| Sistem Operasi | Windows |
| Bahasa Backend | Python 3.12 |
| Kerangka Kerja Backend | FastAPI |
| Kerangka Kerja Frontend | React |
| Build Tool | Vite |
| Styling | Tailwind CSS |
| Visualisasi | Recharts |
| Pengujian Backend | Pytest |
| Model Segmentasi | K-Means |
| Model Rekomendasi | FP-Growth |

## 4. Hasil Pengujian Backend

### 4.1 Pengujian Seluruh Endpoint

Pengujian dilakukan terhadap seluruh 14 endpoint yang tersedia pada Backend.

| Kelompok | Endpoint | Method | Hasil |
|---|---|---|---|
| Pemeriksaan Kesehatan | `/health` | GET | Berhasil |
| Pemeriksaan Kesehatan AI | `/api/v1/ai/health` | GET | Berhasil |
| Analitik | `/api/v1/analytics/overview` | GET | Berhasil |
| Analitik | `/api/v1/analytics/revenue/daily` | GET | Berhasil |
| Analitik | `/api/v1/analytics/revenue/monthly` | GET | Berhasil |
| Analitik | `/api/v1/analytics/sales/weekday` | GET | Berhasil |
| Analitik | `/api/v1/analytics/revenue/distribution` | GET | Berhasil |
| Segmentasi Pelanggan | `/api/v1/segmentation/overview` | GET | Berhasil |
| Segmentasi Pelanggan | `/api/v1/segmentation/profiles` | GET | Berhasil |
| Segmentasi Pelanggan | `/api/v1/segmentation/distribution` | GET | Berhasil |
| Katalog Produk | `/api/v1/recommendations/catalog?q=tea` | GET | Berhasil |
| Segmentasi AI | `/api/v1/ai/segmentation` | POST | Berhasil |
| Rekomendasi AI | `/api/v1/ai/recommendation` | POST | Berhasil |
| Forecasting AI | `/api/v1/ai/forecasting` | POST | Berhasil |

**Ringkasan hasil:**

- Total endpoint diuji: 14.
- Endpoint berhasil: 14.
- Endpoint gagal: 0.
- Seluruh endpoint memberikan respons HTTP 200 pada skenario pengujian normal.

### 4.2 Pengujian Layanan AI

Ketiga layanan AI berhasil dijalankan melalui endpoint Backend.

**a. Segmentasi Pelanggan (Customer Segmentation)**

Pengujian menggunakan dua data pelanggan dengan fitur RFM.

Hasil:
- Status: `success`.
- Model: `Customer Segmentation`.
- Jumlah pelanggan: 2.
- Kedua pelanggan berhasil memperoleh label cluster.

**b. Rekomendasi Produk (Product Recommendation)**

Pengujian menggunakan kode produk `21846` dan `21934`.

Hasil:
- Status: `success`.
- Model: `FP-Growth Recommendation`.
- Produk rekomendasi: `21935`.
- Nama produk: `SUKI SHOULDER BAG`.
- Confidence: sekitar 45,25%.
- Lift: sekitar 27,87.

**c. Prediksi Penjualan (Sales Forecasting)**

Pengujian dilakukan dengan horizon prediksi tujuh hari.

Hasil:
- Status: `success`.
- Model: `Sales Forecasting`.
- Target: `net_product_revenue`.
- Horizon: 7 hari.
- Periode prediksi: 10-16 Desember 2010.
- Model berhasil menghasilkan nilai prediksi untuk seluruh periode.

### 4.3 Pengujian Validasi Input

Pengujian dilakukan untuk memastikan API menolak input yang tidak memenuhi ketentuan.

| No. | Skenario | Hasil |
|---|---|---|
| 1 | Segmentasi tanpa data pelanggan | HTTP 422 |
| 2 | Rekomendasi tanpa daftar produk | HTTP 422 |
| 3 | Horizon forecasting bernilai 0 | HTTP 422 |
| 4 | Pencarian katalog dengan query kurang dari 2 karakter | HTTP 422 |

Seluruh skenario berhasil ditolak menggunakan HTTP 422 sesuai validasi input FastAPI.

## 5. Hasil Pengujian Frontend

### 5.1 Proses Build Frontend

Perintah pengujian:

```powershell
npm.cmd run build
```

Hasil:
- Proses build berhasil.
- Sebanyak 2.889 modul berhasil diproses.
- File produksi berhasil dibuat.
- Tidak ditemukan kesalahan yang menggagalkan proses build.

Catatan performa:
- Ukuran JavaScript hasil build sekitar 854,11 kB sebelum kompresi.
- Ukuran gzip sekitar 249,93 kB.
- Vite memberikan peringatan karena ukuran bundle melebihi 500 kB.

Peringatan tersebut tidak menggagalkan proses build, tetapi menjadi bahan optimasi berikutnya melalui code splitting atau lazy loading.

### 5.2 Pengujian Fitur Antarmuka

Pemeriksaan dilakukan melalui aplikasi Frontend yang dijalankan secara lokal.

| Modul | Hasil Pengujian |
|---|---|
| Dasbor Utama (Overview Dashboard) | Berhasil ditampilkan |
| Analisis Penjualan (Sales Analytics) | Berhasil ditampilkan |
| Segmentasi Pelanggan (Customer Segmentation) | Berhasil ditampilkan |
| Rekomendasi Produk (Product Recommendation) | Berhasil diuji secara end-to-end |
| Navigasi Sidebar | Berfungsi |
| Tampilan parameter dan informasi | Berhasil ditampilkan |

Seluruh halaman utama berhasil dibuka melalui localhost tanpa masalah yang ditemukan selama pemeriksaan.

Pada modul Product Recommendation, alur pencarian produk, pemilihan produk, pengiriman permintaan ke Backend, dan penampilan hasil rekomendasi telah diuji.

## 6. Validasi Data dan Analisis

### 6.1 Rekonsiliasi Pendapatan

Hasil validasi pendapatan temporal:

| Komponen | Nilai |
|---|---:|
| Gross Revenue | £10.305.892,024 |
| Cancellation Value | £630.228,94 |
| Bad Debt Adjustment | £136.552,02 |
| Net Revenue After Bad Debt | £9.539.111,064 |

Rekonsiliasi:

```text
Gross Revenue
- Cancellation Value
- Bad Debt Adjustment
= Net Revenue After Bad Debt
```

```text
10.305.892,024
- 630.228,94
- 136.552,02
= 9.539.111,064
```

Hasil agregasi pendapatan harian, bulanan, dan berdasarkan hari dalam minggu telah direkonsiliasi dengan total pendapatan temporal.

### 6.2 Validasi Segmentasi Pelanggan

Model segmentasi menggunakan K-Means dengan empat cluster.

| Metrik | Hasil |
|---|---:|
| Jumlah pelanggan | 4.285 |
| Jumlah cluster | 4 |
| Silhouette Score | 0,3291 |
| Davies-Bouldin Index | 1,0181 |

Hasil model berhasil disimpan dan digunakan oleh layanan Backend.

### 6.3 Evaluasi Rekomendasi Produk

Model rekomendasi menggunakan algoritma FP-Growth dengan konfigurasi utama minimum support 0,005.

Hasil evaluasi:

| Metrik | FP-Growth | Popularity Baseline |
|---|---:|---:|
| Precision@5 | 21,80% | 4,88% |
| Recall@5 | 11,32% | 2,80% |
| Hit Rate@5 | 59,63% | 21,35% |

Evaluasi dilakukan menggunakan 3.592 kasus.

Konfigurasi FP-Growth dengan minimum support 0,005 memberikan hasil terbaik di antara konfigurasi yang diuji.

## 7. Pengujian Integrasi

Pengujian integrasi dilakukan untuk memastikan komunikasi antara Frontend dan Backend.

Hasil yang telah dikonfirmasi:

- Frontend berhasil mengambil data analitik dari Backend.
- Frontend berhasil menampilkan informasi segmentasi pelanggan.
- Frontend berhasil mencari produk melalui katalog.
- Frontend berhasil mengirim input produk ke layanan rekomendasi.
- Frontend berhasil menampilkan hasil rekomendasi dari model FP-Growth.
- Halaman utama berhasil menampilkan data dan parameter melalui aplikasi lokal.

Forecasting telah berhasil diuji melalui API, tetapi belum diintegrasikan sebagai fitur aktif pada Frontend.

## 8. Temuan dan Catatan Perbaikan

| No. | Temuan | Dampak | Tindak Lanjut |
|---|---|---|---|
| 1 | Ukuran bundle JavaScript melebihi 500 kB | Potensi waktu pemuatan lebih lama | Pertimbangkan lazy loading dan code splitting |
| 2 | Forecasting belum aktif pada Frontend | Prediksi belum dapat digunakan melalui dasbor | Pengembangan integrasi lanjutan |
| 3 | Pengujian keamanan dan performa beban belum dilakukan | Kualitas pada skenario penggunaan intensif belum diketahui | Pengujian lanjutan |

Temuan di atas tidak menghalangi keberhasilan pengujian fungsional yang telah dilakukan, tetapi tetap menjadi bagian dari pengembangan sistem berikutnya.

## 9. Batasan Pengujian

Pengujian yang telah dilakukan berfokus pada fungsi utama aplikasi dan belum mencakup seluruh aspek kualitas perangkat lunak.

Beberapa pengujian lanjutan yang masih dapat dilakukan:

- Pengujian lintas browser dan berbagai ukuran layar.
- Pengujian performa dengan beban pengguna.
- Pengujian keamanan aplikasi.
- Pengujian ketahanan sistem terhadap kegagalan layanan.
- Pengujian menyeluruh pada seluruh skenario penggunaan.
- Optimasi ukuran bundle Frontend.

## 10. Kesimpulan

Berdasarkan hasil pengujian, komponen utama Sales Intelligence System telah berhasil dijalankan sesuai fungsi yang direncanakan.

Seluruh 14 endpoint Backend berhasil memberikan respons HTTP 200 pada skenario pengujian normal. Tiga layanan AI, yaitu Customer Segmentation, Product Recommendation, dan Sales Forecasting, juga berhasil dijalankan.

Pengujian validasi input menunjukkan bahwa seluruh empat skenario input tidak valid berhasil ditolak dengan HTTP 422.

Frontend berhasil dibangun dan seluruh halaman utama dapat diakses melalui localhost. Pemeriksaan tampilan dan fungsi utama juga tidak menemukan masalah selama pengujian.

Validasi data menunjukkan bahwa hasil agregasi pendapatan dapat direkonsiliasi. Model segmentasi dan rekomendasi telah melalui evaluasi menggunakan metrik yang sesuai.

Dengan demikian, fitur utama SIS telah berhasil melalui pengujian fungsional dan integrasi yang dilakukan. Pengujian keamanan, performa beban, dan optimasi lanjutan tetap menjadi ruang pengembangan berikutnya.
