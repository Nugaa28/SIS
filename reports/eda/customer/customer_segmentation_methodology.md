# Metodologi Segmentasi Pelanggan

## 1. Tujuan

Analisis ini bertujuan mengidentifikasi kelompok pelanggan berdasarkan pola transaksi historis menggunakan pendekatan RFM (Recency, Frequency, Monetary) dan algoritma K-Means Clustering.

Hasil segmentasi digunakan sebagai fondasi analisis pelanggan dalam Sales Intelligence System (SIS).

Tujuan analisis:
- Mengidentifikasi karakteristik perilaku pelanggan.
- Mengelompokkan pelanggan berdasarkan pola transaksi.
- Mengevaluasi kualitas dan stabilitas hasil clustering.
- Menghasilkan segmentasi yang dapat digunakan untuk analisis bisnis lanjutan.

## 2. Dataset dan Populasi

Dataset yang digunakan adalah Online Retail II.

Populasi analisis segmentasi pelanggan dibatasi pada pelanggan dengan `CustomerID` valid yang memiliki transaksi penjualan produk dan memenuhi kriteria preprocessing.

Kriteria transaksi:
- `business_category` termasuk `regular_product` atau `special_product`.
- `Quantity` > 0.
- `UnitPrice` > 0.
- Bukan transaksi cancellation.
- `StockCode` tidak null.
- `CustomerID` valid.

Ringkasan populasi:
- Baris penjualan produk yang memenuhi kriteria: 509.260.
- Pelanggan unik: 4.285.
- Pendapatan pelanggan: 8.673.398,09.
- Tanggal snapshot: 2010-12-10.

Transaksi tanpa `CustomerID` tidak dimasukkan ke dalam perhitungan RFM pada tingkat pelanggan, tetapi tetap dipertahankan dalam analisis pendapatan pada tingkat bisnis.

## 3. Rekayasa Fitur RFM

Tiga variabel utama digunakan:

| Fitur | Definisi |
|---|---|
| Recency | Jumlah hari antara tanggal snapshot dan tanggal pembelian terakhir |
| Frequency | Jumlah invoice unik per pelanggan |
| Monetary | Total pendapatan dari penjualan produk yang memenuhi kriteria per pelanggan |

Tanggal snapshot ditetapkan pada 10 Desember 2010, satu hari setelah transaksi terakhir dalam dataset.

Metrik RFM disimpan dalam:

`reports/eda/customer/tables/customer_rfm_metrics.csv`

Penilaian RFM menggunakan skala 1 sampai 5:
- Recency: skor lebih tinggi menunjukkan transaksi yang lebih baru.
- Frequency: skor lebih tinggi menunjukkan transaksi yang lebih sering.
- Monetary: skor lebih tinggi menunjukkan nilai belanja yang lebih tinggi.

## 4. Penilaian Kesiapan Clustering

Sebelum clustering dilakukan, audit dilaksanakan terhadap kelengkapan dan distribusi fitur.

Hasil audit:
- Jumlah pelanggan: 4.285.
- Missing values pada fitur RFM: 0.
- Observasi fitur duplikat: 1.
- Seluruh fitur RFM dapat digunakan.
- Distribusi Frequency dan Monetary menunjukkan skewness yang tinggi.

Transformasi `log1p` dipertimbangkan untuk mengurangi pengaruh distribusi yang sangat menceng.

Outlier tidak dihapus secara otomatis karena dapat merepresentasikan pelanggan bernilai tinggi yang valid.

## 5. Eksperimen Clustering

Algoritma yang digunakan adalah K-Means.

Eksperimen membandingkan tiga konfigurasi:

| Konfigurasi | Transformasi | Scaler |
|---|---|---|
| `raw_standard` | Tidak ada | StandardScaler |
| `log_standard` | `log1p` | StandardScaler |
| `log_robust` | `log1p` | RobustScaler |

Parameter eksperimen:
- Random state: 42.
- `n_init`: 20.
- Nilai K yang diuji: 2 sampai 8.

Hasil eksperimen menunjukkan bahwa `raw_standard` menghasilkan pemisahan yang tidak seimbang sehingga tidak dipilih sebagai konfigurasi utama.

Konfigurasi `log_standard` dan `log_robust` menghasilkan distribusi cluster yang lebih seimbang.

## 6. Pemilihan Model

Tiga kandidat jumlah cluster dibandingkan lebih lanjut, yaitu K=2, K=3, dan K=4.

Hasil evaluasi:

| Konfigurasi | K | Silhouette | Davies-Bouldin |
|---|---:|---:|---:|
| `log_standard` | 2 | 0,4228 | 0,9096 |
| `log_standard` | 3 | 0,3281 | 1,0670 |
| `log_standard` | 4 | 0,3330 | 1,0077 |
| `log_robust` | 2 | 0,4192 | 0,9107 |
| `log_robust` | 3 | 0,3282 | 1,0559 |
| `log_robust` | 4 | 0,3291 | 1,0181 |

K=2 menghasilkan metrik pemisahan terbaik secara umum.

Namun, K=4 dipertahankan sebagai kandidat utama karena menawarkan segmentasi yang lebih terperinci dengan ukuran cluster yang masih memadai.

K=2 dipertahankan sebagai baseline pembanding.

## 7. Stabilitas Clustering

Stabilitas hasil clustering dievaluasi menggunakan Adjusted Rand Index (ARI), dengan membandingkan hasil StandardScaler dan RobustScaler.

| K | Adjusted Rand Index |
|---:|---:|
| 2 | 0,9131 |
| 3 | 0,9057 |
| 4 | 0,9370 |

Hasil menunjukkan konsistensi pengelompokan yang tinggi antara kedua metode scaling.

K=4 menghasilkan ARI tertinggi sebesar 0,9370.

## 8. Validasi Statistik

Uji Kruskal-Wallis digunakan untuk mengevaluasi perbedaan distribusi RFM antar-cluster.

### 8.1 Uji Global

| K | Fitur | H Statistic | Epsilon Squared |
|---:|---|---:|---:|
| 4 | Recency | 2993,559 | 0,6986 |
| 4 | Frequency | 3089,117 | 0,7209 |
| 4 | Monetary | 3241,594 | 0,7565 |

Seluruh pengujian global menghasilkan p-value < 0,001.

### 8.2 Uji Berpasangan

Mann-Whitney U digunakan untuk membandingkan pasangan cluster.

Koreksi Holm diterapkan untuk mengendalikan multiple testing.

Hasil:
- 6 pasangan cluster untuk Recency signifikan.
- 6 pasangan cluster untuk Frequency signifikan.
- 6 pasangan cluster untuk Monetary signifikan.
- Total 18 dari 18 perbandingan signifikan setelah koreksi Holm.

Rank-biserial correlation digunakan sebagai ukuran kecenderungan perbedaan antar-pasangan.

Pengujian ini mendukung keterpisahan statistik cluster pada fitur yang digunakan dalam pembentukan model. Hasilnya bukan validasi independen terhadap manfaat bisnis segmentasi.

## 9. Profil Cluster Akhir

Konfigurasi utama: `log_robust`, K=4.

| Cluster | Pelanggan | Proporsi | Median Recency | Median Frequency | Median Monetary |
|---|---:|---:|---:|---:|---:|
| 0 | 1.391 | 32,46% | 180 | 1 | 250,05 |
| 1 | 1.205 | 28,12% | 64 | 4 | 1.361,28 |
| 2 | 752 | 17,55% | 10 | 10 | 3.544,39 |
| 3 | 937 | 21,87% | 19 | 2 | 491,02 |

### 9.1 Cluster 0: Aktivitas Rendah / Tidak Aktif dalam Waktu Lama

Karakteristik:
- Recency relatif tinggi.
- Frequency rendah.
- Monetary rendah.

Interpretasi:

Pelanggan dengan aktivitas pembelian rendah dan jarak waktu sejak transaksi terakhir yang relatif lama.

Potensi strategi:

Kampanye reaktivasi dan evaluasi penyebab penurunan aktivitas.

### 9.2 Cluster 1: Pelanggan dengan Aktivitas Menengah

Karakteristik:
- Recency menengah.
- Frequency menengah.
- Monetary menengah.

Interpretasi:

Pelanggan dengan pola pembelian dan kontribusi transaksi pada tingkat menengah.

Potensi strategi:

Retensi pelanggan dan peningkatan frekuensi pembelian.

### 9.3 Cluster 2: Pelanggan Aktif Bernilai Tinggi

Karakteristik:
- Recency rendah.
- Frequency tinggi.
- Monetary tinggi.

Interpretasi:

Pelanggan dengan aktivitas pembelian yang relatif baru, frekuensi tinggi, dan nilai transaksi tinggi.

Potensi strategi:

Retensi pelanggan, program loyalitas, dan pengembangan nilai pelanggan.

### 9.4 Cluster 3: Pelanggan Baru dengan Frekuensi Rendah

Karakteristik:
- Recency rendah.
- Frequency rendah.
- Monetary rendah.

Interpretasi:

Pelanggan yang relatif baru melakukan transaksi, tetapi frekuensi dan nilai belanjanya masih rendah.

Potensi strategi:

Mendorong pembelian ulang dan memberikan rekomendasi produk.

## 10. Keterbatasan

Beberapa keterbatasan analisis:
1. Dataset mencakup periode historis sekitar satu tahun.
2. Tanggal snapshot ditetapkan satu hari setelah transaksi terakhir.
3. `CustomerID` yang tidak tersedia tidak dapat dimasukkan ke dalam RFM.
4. Hasil clustering dipengaruhi oleh fitur, transformasi, scaling, dan parameter model.
5. Pengujian statistik menggunakan fitur yang juga digunakan dalam clustering.
6. Interpretasi strategi bisnis masih berupa hipotesis yang perlu diuji lebih lanjut.
7. Segmentasi belum membuktikan peningkatan pendapatan atau retensi pelanggan.

Label cluster merupakan hasil algoritma dan tidak menunjukkan urutan tingkat pelanggan.

## 11. Kesimpulan

Berdasarkan eksperimen dan evaluasi, konfigurasi `log_robust` dengan K=4 dipilih sebagai kandidat utama segmentasi pelanggan SIS.

Pemilihan mempertimbangkan:
- Distribusi ukuran cluster yang memadai.
- Kemudahan interpretasi karakteristik pelanggan.
- Konsistensi antar-scaler dengan ARI 0,9370.
- Perbedaan distribusi RFM antar-cluster yang teridentifikasi melalui pengujian statistik.

K=2 tetap digunakan sebagai baseline pembanding karena menghasilkan metrik silhouette dan Davies-Bouldin yang lebih baik.

Hasil segmentasi ini menjadi fondasi untuk analisis kontribusi pendapatan, perilaku produk, dan peluang strategi bisnis pada tahap berikutnya.
