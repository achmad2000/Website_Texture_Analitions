"""Preprocessing dan energi subband DWT 2D untuk citra tekstur."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pywt

VALID_WAVELETS = ("haar", "db2", "sym2")


def read_rgb(source: str | Path | bytes) -> np.ndarray:
    """Baca gambar JPG/PNG sebagai array RGB uint8."""
    if isinstance(source, bytes):
        handle = BytesIO(source)
    else:
        handle = str(source)
    with Image.open(handle) as image:
        image.load()
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def preprocess(rgb: np.ndarray, image_size: int = 256) -> np.ndarray:
    """Resize, grayscale, dan normalisasi ke 0..1."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Masukan harus berupa gambar RGB (H,W,3).")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return gray.astype(np.float32) / 255.0


def subbands(gray: np.ndarray, wavelet: str = "haar", level: int = 2) -> dict[str, np.ndarray]:
    """Peta subband LLn, LHn, HLn, HHn, ..., LH1, HL1, HH1."""
    if wavelet not in VALID_WAVELETS:
        raise ValueError(f"Wavelet tidak didukung: {wavelet}")
    if level not in (1, 2):
        raise ValueError("Level DWT hanya 1 atau 2.")
    coeffs = pywt.wavedec2(gray, wavelet=wavelet, level=level)
    bands = {f"LL{level}": coeffs[0]}
    for i, (cH, cV, cD) in enumerate(coeffs[1:]):
        lv = level - i
        # Konvensi penamaan ditetapkan sesuai dokumentasi pywt:
        # cH -> LH, cV -> HL, cD -> HH
        bands[f"LH{lv}"] = cH
        bands[f"HL{lv}"] = cV
        bands[f"HH{lv}"] = cD
    return bands


def feature_vector(rgb: np.ndarray, wavelet: str = "haar", level: int = 2, image_size: int = 256) -> tuple[np.ndarray, dict[str, float]]:
    gray = preprocess(rgb, image_size)
    bands = subbands(gray, wavelet, level)
    energies = {name: float(np.mean(band.astype(np.float64) ** 2)) for name, band in bands.items()}
    return np.asarray(list(energies.values()), dtype=np.float64), energies


def band_preview(array: np.ndarray) -> np.ndarray:
    """Visualisasi koefisien absolut per subband (bukan citra asli)."""
    values = np.log1p(np.abs(array.astype(np.float32)))
    return cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def patch_features(rgb: np.ndarray, grid: int = 8, wavelet: str = "haar") -> np.ndarray:
    """Fitur energi DWT level-1 untuk tiap patch, urutan row-major."""
    gray = preprocess(rgb)
    side = gray.shape[0] // grid
    vectors = []
    for r in range(grid):
        for c in range(grid):
            patch = gray[r * side:(r + 1) * side, c * side:(c + 1) * side]
            bands = subbands(patch, wavelet=wavelet, level=1)
            vectors.append([float(np.mean(v.astype(np.float64) ** 2)) for v in bands.values()])
    return np.asarray(vectors, dtype=np.float64)


def build_heatmap(rgb: np.ndarray, patch_scores: np.ndarray, grid: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Visualisasi patch dengan skor > 0; hanya indikasi, bukan segmentasi piksel tervalidasi."""
    h, w = rgb.shape[:2]
    scores = patch_scores.reshape(grid, grid)
    abnormal = np.maximum(scores, 0)
    if abnormal.max() <= 0:
        intensity = np.zeros((grid, grid), dtype=np.uint8)
    else:
        intensity = np.clip(255 * abnormal / abnormal.max(), 0, 255).astype(np.uint8)
    intensity = cv2.resize(intensity, (w, h), interpolation=cv2.INTER_NEAREST)
    heatmap = cv2.applyColorMap(intensity, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    mask = (intensity > 0).astype(np.uint8)
    alpha = (mask.astype(np.float32) * 0.38)[:, :, None]
    overlay = (rgb.astype(np.float32) * (1 - alpha) + heatmap.astype(np.float32) * alpha).astype(np.uint8)
    return overlay, mask * 255
