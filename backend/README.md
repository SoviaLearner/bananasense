# BananaSense API

Jalankan dari root project:

```powershell
uvicorn backend.api:app --reload --port 8017
```

## Model prediksi

`/api/predict` sekarang memakai **CNN + LSTM** hasil eksperimen hybrid (`experiments/eksperimen_hybrid_cnn_hasil.ipynb`), bukan CNN tunggal yang lama. Model ini **dua input**: citra (128x128) + 22 fitur RFE (warna RGB/HSV, histogram, tekstur GLCM). `predict_image()` di `src/bananasense/predict.py` mendeteksi otomatis apakah model yang dimuat satu atau dua input, dan untuk model dua input ia menghitung ulang 63 fitur dari citra yang diupload (`pipeline/fitur.py`, murni numpy/PIL/scipy/skimage — tidak butuh Spark/PostgreSQL saat prediksi) lalu memilih 22 kolom sesuai `models/fitur_rfe.json` (urutannya harus sama persis dengan saat training; file ini disalin dari `experiments/hasil_eksperimen/ringkasan_hasil.json`).

Folder `models/` lokal perlu berisi:
- `bananasense.keras` — salinan `experiments/hasil_eksperimen/best_model.keras`
- `fitur_rfe.json` — daftar 22 nama fitur RFE (dilacak di git, tidak seperti `*.keras` yang diabaikan)

`requirements.txt` kini juga menyertakan `scipy` dan `scikit-image` (dipakai `pipeline/fitur.py`).

## Hugging Face

Backend akan memakai file lokal di `models/` jika tersedia. Jika tidak, backend otomatis mengambil model dan metadata dari Hugging Face berdasarkan environment variable:

```text
HF_REPO_ID=username/bananasense-cnn
HF_MODEL_FILENAME=bananasense.keras
HF_TOKEN=hf_...
FRONTEND_ORIGIN=https://project-kamu.vercel.app
```

Upload artifact setelah training:

```powershell
python scripts/upload_huggingface.py `
  --repo-id username/bananasense-cnn `
  --repo-type model `
  --path models `
  --token hf_TOKEN_KAMU
```

> Supaya deployment Render (yang mengambil model dari Hugging Face Hub, bukan dari git) ikut memakai CNN+LSTM yang baru, jalankan ulang perintah upload di atas setelah `models/bananasense.keras` dan `models/fitur_rfe.json` diperbarui — keduanya akan ikut terupload karena `upload_huggingface.py` mengunggah seluruh isi folder `models/`.

Untuk dataset, gunakan repo terpisah bertipe `dataset` dan upload folder `data`:

```powershell
python scripts/upload_huggingface.py `
  --repo-id username/bananasense-dataset `
  --repo-type dataset `
  --path data `
  --token hf_TOKEN_KAMU
```

Endpoint yang tersedia:

- `GET /api/health`
- `GET /api/metrics`
- `POST /api/predict` dengan field multipart `file`
