# BananaSense

Klasifikasi tingkat kematangan pisang menggunakan CNN berbasis citra digital.

## Dataset

Dataset sudah tersedia dalam dua bagian:

```text
data/
├── train/
│   ├── mentah/
│   ├── setengah-matang/
│   ├── matang/
│   └── terlalu-matang/
└── test/
    ├── mentah/
    ├── setengah-matang/
    ├── matang/
    └── terlalu-matang/
```

## Pipeline preprocessing: HDFS → Spark → RFE → PostgreSQL

Sebelum dianalisis model, data melewati ekstraksi dan seleksi fitur (detail di `pipeline/README.md`):

1. `python -m pipeline.unggah_hdfs` — citra mentah (belum di-preprocessing) disimpan ke HDFS `/bananasense/raw`.
2. `python -m pipeline.ekstraksi_spark` — Spark membaca citra dari HDFS dan mengekstraksi 63 fitur numerik (warna RGB/HSV, histogram HSV, tekstur GLCM) secara terdistribusi, lalu menyimpannya ke PostgreSQL.
3. `python -m pipeline.seleksi_rfe` — Recursive Feature Elimination (Random Forest, jumlah fitur dipilih RFECV) memilih fitur dengan importance tertinggi; hasilnya disimpan ke PostgreSQL (`rfe_kurva`, `rfe_peringkat`, `fitur_terpilih`).

Klaster HDFS + Spark + PostgreSQL untuk uji lokal tersedia di `pipeline/docker/docker-compose.yml`.

## Eksperimen model hybrid

`experiments/eksperimen_hybrid_cnn.ipynb` membaca citra dari HDFS dan fitur terpilih dari PostgreSQL. Notebook ini mengoptimasi parameter CNN, melatih CNN + LSTM, CNN + AlexNet, dan CNN + BiLSTM (dua input: citra + fitur), lalu memilih best model dengan Categorical Cross-Entropy, Focal Loss, PR Curve, dan MCC. Hasil eksekusinya ada di `experiments/eksperimen_hybrid_cnn_hasil.ipynb` dan `experiments/hasil_eksperimen/`.

Best model (CNN + LSTM) dari eksperimen ini juga yang dipakai `backend/api.py` untuk endpoint `/api/predict` (lihat `backend/README.md` bagian "Model prediksi").

## Instalasi

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Training CNN

Jalankan dari root `C:\Semester5-SDT\Banana Sense`:

```powershell
$env:TF_ENABLE_ONEDNN_OPTS = "0"
$env:TF_NUM_INTRAOP_THREADS = "2"
$env:TF_NUM_INTEROP_THREADS = "2"
.venv\Scripts\python.exe -m src.bananasense.train --epochs 30 --batch-size 16
```

Sebelum training, cek dataset:

```powershell
python scripts/check_dataset.py
```

Training akan menghasilkan:

- `models/bananasense.keras`: model CNN
- `models/training_history.json`: loss, accuracy, gradient norm, dan learning rate setiap epoch
- `models/metrics.json`: akurasi, loss, dan classification report
- `models/confusion_matrix.json`: confusion matrix data test
- `models/class_names.json`: urutan label model

Sebanyak 20% citra dari `data/train/` digunakan sebagai validation dengan stratified split agar setiap kelas tetap terwakili. Citra di `data/test/` hanya digunakan untuk evaluasi akhir agar hasil pengukuran tidak bocor.

## Menjalankan dashboard Next.js

Terminal 1 — backend CNN:

```powershell
uvicorn backend.api:app --reload --port 8017
```

Terminal 2 — frontend:

```powershell
cd frontend
copy .env.example .env.local
npm install
npm run dev
```

Buka `http://localhost:3001`. Dashboard Next.js menerima gambar dari file atau kamera langsung. Output menampilkan prediksi, confidence setiap kelas, epoch terbaik, validation accuracy, test accuracy, grafik loss/accuracy, dan visualisasi gradient descent.

## Arsitektur aplikasi

```text
Next.js frontend (port 3001)
        │ upload / kamera
        ▼
FastAPI backend (port 8017)
        │ load model lokal atau Hugging Face
        ▼
CNN BananaSense + metrics training
```

Untuk deployment, simpan model dan metadata di Hugging Face Model Hub. Dataset train/test dapat disimpan di Hugging Face Dataset Hub. Backend FastAPI otomatis mengambil artifact dari Hugging Face jika folder `models/` tidak tersedia.

Deploy backend menggunakan `render.yaml`, lalu isi `HF_REPO_ID`, `HF_TOKEN`, dan `FRONTEND_ORIGIN` di environment Render. Di Vercel, pilih folder `frontend` sebagai Root Directory dan isi `NEXT_PUBLIC_API_URL` dengan URL backend Render.

## Arti gradient descent

Model memperbarui bobot menggunakan rumus:

```text
θ baru = θ lama − learning_rate × gradient(loss)
```

`gradient_norm` dicatat setiap epoch supaya proses perubahan gradien dapat diamati di dashboard.

## Cara melihat gradient descent

1. Jalankan training sampai selesai dengan `python -m src.bananasense.train --epochs 30 --batch-size 32`.
2. Pastikan `models/training_history.json` sudah terbentuk.
3. Jalankan backend pada port unik `8017`.
4. Jalankan frontend Next.js pada `http://localhost:3001`.
5. Buka bagian **Training intelligence → Gradient descent** untuk melihat formula update bobot, gradient norm awal/akhir, dan learning rate terakhir.
6. Buka bagian **Model snapshot** untuk melihat test accuracy dan best epoch.

Nilai `best_epoch` adalah epoch dengan `val_accuracy` tertinggi. Model yang disimpan sudah memakai bobot terbaik karena training menggunakan early stopping dan `restore_best_weights=True`.

Flowchart lengkap tersedia di `docs/flowchart-cnn.md`.

Dokumentasi laporan proyek lengkap tersedia di `docs/laporan-proyek.md`, termasuk hasil training, grafik, best epoch, struktur CNN, cara menjalankan, pengujian API, dan deployment.

Frontend memiliki dua tampilan: `/` untuk User (splash, upload, kamera, prediksi) dan `/admin` untuk evaluasi model (classification report, MCC, confusion matrix, grafik training, serta gradient descent). Keduanya mendukung mode terang dan gelap.
