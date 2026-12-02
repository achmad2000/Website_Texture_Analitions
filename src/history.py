"""Catatan hasil prediksi lokal dalam CSV dan PDF ringkas."""
from __future__ import annotations

import csv
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = ROOT / "outputs" / "history.csv"
FIELDS = ["waktu", "kategori", "nama_file", "prediksi", "skor_anomali", "margin_svm"]


def save_history(category: str, filename: str, prediction: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = HISTORY_PATH.exists() and HISTORY_PATH.stat().st_size > 0
    with HISTORY_PATH.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(dict(waktu=datetime.now().astimezone().isoformat(timespec="seconds"),
                             kategori=category, nama_file=Path(filename).name,
                             prediksi="ANOMALI" if prediction["prediction"] else "NORMAL",
                             skor_anomali=f"{prediction['score']:.6f}",
                             margin_svm=f"{prediction['margin']:.6f}"))


def read_history() -> pd.DataFrame:
    if not HISTORY_PATH.exists() or HISTORY_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(HISTORY_PATH)


def make_pdf(category: str, filename: str, prediction: dict) -> bytes:
    out = BytesIO()
    pdf = canvas.Canvas(out, pagesize=A4)
    pdf.setTitle("Laporan Prediksi Anomali Tekstur")
    y = A4[1] - 55
    pdf.setFont("Helvetica-Bold", 17)
    pdf.drawString(48, y, "Laporan Deteksi Anomali Tekstur")
    pdf.setFont("Helvetica", 11)
    lines = [
        "Prototipe akademik DWT 2D + One-Class SVM",
        f"Waktu: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"Kategori: {category}",
        f"File: {Path(filename).name[:75]}",
        f"Hasil: {'ANOMALI' if prediction['prediction'] else 'NORMAL'}",
        f"Skor anomali relatif terhadap ambang: {prediction['score']:+.6f}",
        "",
        "Energi subband DWT:",
    ]
    for line in lines:
        y -= 24
        pdf.drawString(48, y, line)
    for name, val in prediction["energies"].items():
        y -= 19
        pdf.drawString(65, y, f"{name}: {val:.8f}")
    y -= 45
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(48, y, "Hasil indikatif penelitian; bukan sertifikasi mutu atau alat inspeksi resmi.")
    pdf.save()
    return out.getvalue()
