from io import BytesIO

import numpy as np
from PIL import Image

from .config import IMAGE_SIZE, MODEL_IMG_SIZE

try:
    # Dipakai hanya kalau model yang dimuat punya cabang fitur RFE (dua input: citra + fitur).
    # pipeline/fitur.py murni numpy/PIL/scipy/skimage, tidak butuh Spark/PostgreSQL untuk ini.
    from pipeline.fitur import FEATURE_NAMES, extract_features
except ImportError:  # pragma: no cover - fallback kalau paket pipeline tidak terpasang
    FEATURE_NAMES, extract_features = None, None


def _to_bytes(image_source):
    if hasattr(image_source, "read"):
        return image_source.read()
    if isinstance(image_source, (bytes, bytearray)):
        return bytes(image_source)
    with open(image_source, "rb") as fh:
        return fh.read()


def _feature_vector(image_bytes, feature_names):
    """Hitung ulang 63 fitur dari citra yang sama lalu ambil subset RFE sesuai urutan training.

    Urutan feature_names HARUS persis sama dengan urutan kolom saat training (lihat
    models/fitur_rfe.json, disalin dari experiments/hasil_eksperimen/ringkasan_hasil.json).
    """
    vector_63, _info = extract_features(image_bytes)
    index = {name: i for i, name in enumerate(FEATURE_NAMES)}
    return np.array([vector_63[index[name]] for name in feature_names], dtype="float32")


def predict_image(image_source, model, class_names, feature_names=None):
    """Prediksi satu citra. `model` boleh model satu-input (citra saja, format lama) atau
    dua-input (citra + fitur RFE, model CNN+LSTM hasil eksperimen) -- dideteksi otomatis dari
    jumlah input model. `feature_names` wajib diisi untuk model dua-input."""
    image_bytes = _to_bytes(image_source)
    is_dual_input = len(getattr(model, "inputs", []) or []) == 2

    if is_dual_input and feature_names and extract_features is not None:
        image = Image.open(BytesIO(image_bytes)).convert("RGB").resize(MODEL_IMG_SIZE)
        citra = np.expand_dims(np.asarray(image, dtype="float32"), axis=0)
        fitur = np.expand_dims(_feature_vector(image_bytes, feature_names), axis=0)
        probabilities = model.predict([citra, fitur], verbose=0)[0]
    else:
        image = Image.open(BytesIO(image_bytes)).convert("RGB").resize(IMAGE_SIZE)
        citra = np.expand_dims(np.asarray(image, dtype="float32"), axis=0)
        probabilities = model.predict(citra, verbose=0)[0]

    order = np.argsort(probabilities)[::-1]
    results = [
        {"label": class_names[index], "probability": float(probabilities[index])}
        for index in order
    ]
    return results[0], results
