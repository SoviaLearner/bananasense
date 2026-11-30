"""Ekstraksi 63 fitur numerik dari satu citra pisang.

Kelompok fitur (semuanya dihitung pada area pisang, bukan latar belakang):

| Kelompok        | Isi                                                   | Jumlah |
|-----------------|-------------------------------------------------------|-------:|
| Warna RGB       | mean, std, skewness, kurtosis untuk R, G, B           | 12 |
| Warna HSV       | mean, std, skewness, kurtosis untuk H, S, V           | 12 |
| Histogram HSV   | histogram 8 bin ternormalisasi untuk H, S, V          | 24 |
| Tekstur GLCM    | contrast, dissimilarity, homogeneity, energy,         | 15 |
|                 | correlation pada jarak 1, 2, 4 piksel (rata-rata 4 sudut) |    |
| **Total**       |                                                       | **63** |

Latar belakang citra berwarna putih/abu-abu (saturasi rendah), sedangkan
kulit pisang bersaturasi tinggi, jadi area pisang dipisahkan dengan
ambang Otsu pada kanal Saturation.
"""
from io import BytesIO

import numpy as np
from PIL import Image
from scipy import ndimage, stats
from skimage.color import rgb2hsv
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import threshold_otsu

HIST_BINS = 8
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_LEVELS = 64
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
STATS = ("mean", "std", "skew", "kurt")

FEATURE_GROUPS = {}
for ch in ("R", "G", "B"):
    for s in STATS:
        FEATURE_GROUPS[f"rgb_{ch}_{s}"] = "Warna RGB"
for ch in ("H", "S", "V"):
    for s in STATS:
        FEATURE_GROUPS[f"hsv_{ch}_{s}"] = "Warna HSV"
for ch in ("H", "S", "V"):
    for b in range(HIST_BINS):
        FEATURE_GROUPS[f"hist_{ch}_{b}"] = "Histogram HSV"
for prop in GLCM_PROPS:
    for d in GLCM_DISTANCES:
        FEATURE_GROUPS[f"glcm_{prop}_d{d}"] = "Tekstur GLCM"
FEATURE_NAMES = list(FEATURE_GROUPS)
assert len(FEATURE_NAMES) == 63, len(FEATURE_NAMES)


def foreground_mask(hsv):
    """Area pisang = saturasi di atas ambang Otsu, dibersihkan, ambil komponen terbesar."""
    sat = hsv[..., 1]
    mask = sat > max(threshold_otsu(sat), 0.12)
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        mask = lab == (np.argmax(sizes) + 1)
    if mask.mean() < 0.01:          # segmentasi gagal: pakai seluruh citra
        mask = np.ones_like(mask, dtype=bool)
    return mask


def _moments(x):
    std = x.std()
    if std < 1e-8:
        return [float(x.mean()), 0.0, 0.0, 0.0]
    return [float(x.mean()), float(std), float(stats.skew(x)), float(stats.kurtosis(x))]


def extract_features(image_bytes):
    """bytes JPEG/PNG -> (vektor 63 fitur, info citra)."""
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    rgb = np.asarray(img, dtype=np.float64) / 255.0
    hsv = rgb2hsv(rgb)
    mask = foreground_mask(hsv)

    feats = []
    for c in range(3):
        feats += _moments(rgb[..., c][mask])
    for c in range(3):
        feats += _moments(hsv[..., c][mask])
    for c in range(3):
        h, _ = np.histogram(hsv[..., c][mask], bins=HIST_BINS, range=(0.0, 1.0))
        feats += (h / max(h.sum(), 1)).tolist()

    # GLCM pada kotak pembatas area pisang (citra keabuan, 64 tingkat)
    rows, cols = np.where(mask)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    gray = np.asarray(img.convert("L"), dtype=np.uint16)[r0:r1, c0:c1]
    q = (gray * GLCM_LEVELS // 256).astype(np.uint8)
    glcm = graycomatrix(q, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    for prop in GLCM_PROPS:
        feats += graycoprops(glcm, prop).mean(axis=1).tolist()   # rata-rata 4 sudut per jarak

    info = {"lebar": img.width, "tinggi": img.height, "rasio_area_pisang": float(mask.mean())}
    return np.nan_to_num(np.array(feats, dtype=np.float64)), info
