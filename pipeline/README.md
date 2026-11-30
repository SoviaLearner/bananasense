# Pipeline preprocessing BananaSense: HDFS → Spark → RFE → PostgreSQL

Sebelum citra dianalisis model, data melewati tiga langkah:

```
data/train, data/test
   │  1. unggah_hdfs.py      citra mentah (belum di-preprocessing) disimpan ke HDFS
   ▼
HDFS  /bananasense/raw/{train,test}/<kelas>/*.jpg
   │  2. ekstraksi_spark.py  Spark membaca citra dari HDFS (binaryFile), membagi ke 8 partisi,
   │                         setiap executor menghitung 63 fitur (mapInPandas)
   ▼
PostgreSQL  citra_mentah, fitur_ekstraksi (63 fitur)
   │  3. seleksi_rfe.py      Recursive Feature Elimination (Random Forest) + RFECV memilih jumlah fitur
   │                         (dilatih di split train saja) -> 22 fitur pada eksekusi terakhir
   ▼
PostgreSQL  rfe_kurva, rfe_peringkat, fitur_terpilih
   │
   ▼
experiments/eksperimen_hybrid_cnn.ipynb   citra dari HDFS + fitur terpilih dari PostgreSQL → model dua input
```

## 63 fitur yang diekstraksi (`fitur.py`)

Semua fitur dihitung pada **area pisang saja**. Latar belakang foto putih/abu-abu bersaturasi rendah, jadi area pisang dipisahkan dengan ambang Otsu pada kanal Saturation (HSV), lalu dibersihkan dengan *opening*, *fill holes*, dan komponen terbesar.

| Kelompok | Isi | Jumlah |
|---|---|---:|
| Warna RGB | mean, std, skewness, kurtosis untuk R, G, B | 12 |
| Warna HSV | mean, std, skewness, kurtosis untuk H, S, V | 12 |
| Histogram HSV | histogram 8 bin ternormalisasi untuk H, S, V | 24 |
| Tekstur GLCM | contrast, dissimilarity, homogeneity, energy, correlation pada jarak 1, 2, 4 piksel (rata-rata sudut 0°, 45°, 90°, 135°; citra keabuan 64 tingkat) | 15 |
| **Total** | | **63** |

## Seleksi fitur RFE (`seleksi_rfe.py`)

- Estimator: Random Forest (200 pohon). Setiap iterasi RFE membuang 1 fitur dengan *importance* terkecil.
- Jumlah fitur tidak dipatok. **RFECV** (5-fold stratified, skor MCC) mengukur kinerja untuk setiap jumlah fitur 63 → 1, lalu dipilih jumlah fitur **terkecil** yang MCC-nya masih dalam satu *standard error* dari MCC terbaik (aturan 1-SE). Pada eksekusi terakhir: MCC terbaik 0,9581 di 62 fitur, ambang 1-SE 0,9526 → **22 fitur**.
- Sebagai pengecekan, Random Forest di data validasi: 63 fitur MCC 0,9593 vs 22 fitur MCC 0,9501.
- RFE hanya dilatih pada split **train** (1.192 citra). Split val dan test tidak dipakai, supaya tidak ada kebocoran data.
- Pembagian data disimpan di kolom `citra_mentah.split`: test = folder `data/test`, sedangkan folder `data/train` dibagi 80:20 secara stratified (seed 42) menjadi train/val, sama seperti `src/bananasense/data.py`.

## Tabel PostgreSQL (`sql/schema.sql`)

| Tabel | Isi |
|---|---|
| `citra_mentah` | metadata citra: `rel_path`, `hdfs_path`, label, split, ukuran, rasio area pisang |
| `fitur_ekstraksi` | 63 fitur per citra |
| `rfe_kurva` | MCC validasi silang (rata-rata dan std) untuk setiap jumlah fitur 1–63 |
| `rfe_peringkat` | urutan eliminasi ke-63 fitur, peringkat RFE (1 = terpilih), importance fitur terpilih |
| `fitur_terpilih` | nilai fitur terpilih per citra (dipakai model) |

`sql/bananasense_dump.sql` berisi isi kelima tabel dari eksekusi terakhir. Bisa dipulihkan langsung dengan `psql -d bananasense -f pipeline/sql/bananasense_dump.sql` tanpa menjalankan ulang Spark. Kolom `hdfs_path` di dump berisi alamat HDFS saat eksekusi (`hdfs://127.0.0.1:8020/...`); jika NameNode Anda beralamat lain, jalankan ulang `ekstraksi_spark.py` agar kolom itu diperbarui.

## Eksekusi terakhir

| Langkah | Hasil | Log |
|---|---|---|
| Unggah ke HDFS | 1.865 citra mentah (train 1.490, test 375) di `hdfs://127.0.0.1:8020/bananasense/raw` | `log_unggah_hdfs.txt` |
| Ekstraksi Spark | 1.865 × 63 fitur, 8 partisi (233–234 citra per partisi), 50 detik | `log_ekstraksi_spark.txt` |
| Seleksi RFE | 22 dari 63 fitur (9 histogram HSV, 6 GLCM, 4 RGB, 3 HSV); RFECV MCC 0,9535 pada 22 fitur vs 0,9581 terbaik | `log_seleksi_rfe.txt` |

Lingkungan: HDFS Apache Hadoop 2.7.3 (1 NameNode + 1 DataNode, replikasi 1), Spark 4.3 `local[2]`, PostgreSQL 16. Verifikasi: fitur 25 citra acak dihitung ulang tanpa Spark langsung dari file lokal dan identik dengan isi PostgreSQL.

## Konfigurasi (`config.py`, lewat environment variable)

| Variabel | Default | Keterangan |
|---|---|---|
| `HDFS_URI` | `hdfs://namenode:8020` | alamat HDFS; `file:///folder` untuk pengganti lokal |
| `HDFS_RAW_DIR` | `/bananasense/raw` | folder citra mentah di HDFS |
| `SPARK_MASTER` | `local[*]` | `spark://host:7077` untuk klaster Spark |
| `SPARK_DRIVER_HOST` | – | hostname driver bila executor ada di mesin lain |
| `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD` | `localhost`, `5432`, `bananasense`, `bananasense`, `bananasense` | koneksi PostgreSQL |
| `RFE_N_FEATURES` | `0` | `0` = otomatis (RFECV + aturan 1-SE); angka lain memaksa jumlah fitur |

## Cara menjalankan

### A. Klaster Docker (HDFS + Spark + PostgreSQL)

> File Docker ini belum diuji karena lingkungan tempat pipeline dikembangkan tidak bisa mengunduh image Docker. Eksekusi terakhir memakai cara B dengan HDFS sungguhan (lihat bagian *Eksekusi terakhir*).

```bash
cd pipeline/docker
docker compose build
docker compose up -d namenode datanode postgres spark-master spark-worker
docker compose run --rm pipeline          # unggah HDFS -> ekstraksi Spark -> RFE
```

HDFS UI: http://localhost:9870 · Spark UI: http://localhost:8080 · PostgreSQL: `localhost:5432`.

### B. Tanpa Docker (HDFS dan PostgreSQL sudah tersedia)

```bash
pip install -r pipeline/requirements.txt
export HDFS_URI=hdfs://<namenode>:8020 PGHOST=<host-postgres>
python -m pipeline.unggah_hdfs
python -m pipeline.ekstraksi_spark
python -m pipeline.seleksi_rfe
```

Unggah ke HDFS memakan waktu sekitar 10 menit karena setiap citra kecil (±4 KB) menjadi satu blok HDFS tersendiri; ekstraksi dan RFE hanya beberapa menit.

Untuk uji cepat tanpa HDFS, gunakan `HDFS_URI=file:///tmp/hdfs_lokal`. Kodenya sama persis karena Spark dan Hadoop FileSystem API memperlakukan `hdfs://` dan `file://` dengan cara yang sama.

### Menjalankan eksperimen model

```bash
cd experiments
jupyter nbconvert --to notebook --execute eksperimen_hybrid_cnn.ipynb --output eksperimen_hybrid_cnn_hasil.ipynb
```

Notebook memakai environment variable yang sama untuk membaca citra dari HDFS dan fitur dari PostgreSQL.

> Catatan: impor `psycopg2` sebelum TensorFlow. Jika urutannya terbalik, `psycopg2.connect` bisa *segmentation fault* karena bentrok pustaka SSL. Notebook sudah mengatur urutan ini.
