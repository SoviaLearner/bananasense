from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "train"
TEST_DIR = PROJECT_ROOT / "data" / "test"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "bananasense.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
LABELS_PATH = MODEL_DIR / "class_names.json"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.json"
# Nama 22 fitur RFE, urut sesuai kolom saat training (lihat experiments/hasil_eksperimen/ringkasan_hasil.json).
# Dipakai predict.py untuk menyusun ulang vektor fitur dari citra yang diupload saat prediksi.
RFE_FEATURES_PATH = MODEL_DIR / "fitur_rfe.json"

IMAGE_SIZE = (160, 160)
# Model CNN+LSTM (dua input: citra + 22 fitur RFE) hasil eksperimen hybrid dilatih pada 128x128,
# bukan IMAGE_SIZE di atas (itu dipakai skrip training CNN tunggal yang lama). predict.py memakai ini.
MODEL_IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42
CLASS_NAMES = ["mentah", "setengah-matang", "matang", "terlalu-matang"]
