"""Konfigurasi pipeline preprocessing BananaSense.

Semua alamat dibaca dari environment variable sehingga kode yang sama bisa
dipakai untuk HDFS sungguhan (hdfs://namenode:8020) maupun pengganti lokal
(file:///...) tanpa mengubah kode.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- HDFS: tempat dataset citra mentah (belum di-preprocessing) ---
HDFS_URI = os.getenv("HDFS_URI", "hdfs://namenode:8020").rstrip("/")
HDFS_RAW_DIR = os.getenv("HDFS_RAW_DIR", "/bananasense/raw")
HDFS_RAW_PATH = f"{HDFS_URI}{HDFS_RAW_DIR}"
LOCAL_DATA_DIR = Path(os.getenv("LOCAL_DATA_DIR", PROJECT_ROOT / "data"))

# --- Spark ---
SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]")
SPARK_PARTITIONS = int(os.getenv("SPARK_PARTITIONS", "8"))

# --- PostgreSQL: tempat hasil ekstraksi dan seleksi fitur ---
PG = dict(
    host=os.getenv("PGHOST", "localhost"),
    port=int(os.getenv("PGPORT", "5432")),
    dbname=os.getenv("PGDATABASE", "bananasense"),
    user=os.getenv("PGUSER", "bananasense"),
    password=os.getenv("PGPASSWORD", "bananasense"),
)

# --- Dataset dan seleksi fitur ---
CLASS_NAMES = ["mentah", "setengah-matang", "matang", "terlalu-matang"]
SEED = 42
VAL_SIZE = 0.20          # 20% dari folder train menjadi validasi (sama dengan src/bananasense/data.py)
RFE_N_FEATURES = int(os.getenv("RFE_N_FEATURES", "0"))   # 0 = otomatis (RFECV + aturan 1-SE)
RFE_CV_FOLDS = 5
RFE_TREES = int(os.getenv("RFE_TREES", "200"))
