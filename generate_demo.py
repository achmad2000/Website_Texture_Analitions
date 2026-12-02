"""Data sintetis untuk tes aplikasi, BUKAN data MVTec atau benchmark akurasi."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def texture(rng: np.random.Generator, defect: bool = False) -> np.ndarray:
    yy, xx = np.mgrid[:256, :256]
    # Tekstur berulang dengan noise kecil, meniru pola periodik abstrak.
    phase = rng.uniform(-0.1, 0.1)
    base = 132 + 22 * np.sin((xx / 8.5) + phase) + 15 * np.cos((yy / 11.0) - phase)
    base += rng.normal(0, 5, size=(256, 256))
    img = np.clip(base, 0, 255).astype(np.uint8)
    if defect:
        # Zona anomali terang/gelap berbentuk patch tidak beraturan.
        x = int(rng.integers(45, 170))
        y = int(rng.integers(50, 175))
        w = int(rng.integers(28, 65))
        h = int(rng.integers(25, 64))
        img[y:y+h, x:x+w] = np.clip(rng.normal(205, 25, (h, w)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def generate() -> Path:
    dest = ROOT / "dataset" / "demo_sintetis"
    folders = {"train/good": 44, "test/good": 12, "test/defect": 12}
    rng = np.random.default_rng(2026)
    for folder, n in folders.items():
        target = dest / folder
        target.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            image = texture(rng, defect=folder == "test/defect")
            cv2.imwrite(str(target / f"{i:03d}.png"), image)
    return dest


if __name__ == "__main__":
    print(f"Dataset demo: {generate()}")
