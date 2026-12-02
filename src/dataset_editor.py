"""Manajemen dataset lokal: lihat, pindah label, ganti nama, sampah, dan kategori.

Semua operasi dibatasi ke DATASET_DIR/<kategori> untuk mencegah path traversal.
Menghapus foto secara default memindahkan ke .trash, bukan menghilangkannya permanen.
"""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .dataset_manager import clean_category
from .pipeline import DATASET_DIR, MODEL_DIR, category_names, images_in

SECTION_LABELS = {
    "train/good": "Normal untuk training",
    "test/good": "Normal untuk evaluasi",
    "test/defect": "Cacat untuk evaluasi",
}
SUPPORTED = {".png", ".jpg", ".jpeg"}


def _category_dir(category: str, root: Path = DATASET_DIR) -> Path:
    category = clean_category(category)
    folder = root / category
    if folder.is_symlink():
        raise ValueError("Folder kategori tidak boleh berupa symbolic link.")
    return folder


def _validate_filename(name: str) -> str:
    if (not name or name in {".", ".."} or name.strip() != name or
            "/" in name or "\\" in name or "\x00" in name):
        raise ValueError("Nama file tidak valid.")
    if Path(name).suffix.lower() not in SUPPORTED:
        raise ValueError("Gambar harus berakhiran .png, .jpg, atau .jpeg.")
    return name


def _parts(relative_path: str, *, trash: bool = False) -> tuple[str, str]:
    # Only ordinary relative files; reject absolute paths, recursion, and hidden dirs.
    parts = relative_path.replace("\\", "/").split("/")
    if trash:
        if len(parts) != 4 or parts[0] != ".trash":
            raise ValueError("Path sampah tidak valid.")
        parts = parts[1:]
    if len(parts) != 3:
        raise ValueError("Struktur folder gambar tidak valid.")
    a, b, name = parts
    if a == "train" and b != "good":
        raise ValueError("Gambar training harus berada dalam train/good.")
    if a not in {"train", "test"} or not b or b in {".", ".."} or b.startswith("."):
        raise ValueError("Lokasi gambar tidak diizinkan.")
    _validate_filename(name)
    return f"{a}/{b}", name


def _safe_image(category: str, relative_path: str, *, trash: bool = False,
                root: Path = DATASET_DIR) -> Path:
    folder = _category_dir(category, root)
    _parts(relative_path, trash=trash)
    candidate = folder.joinpath(*relative_path.replace("\\", "/").split("/"))
    # Symlinks are not allowed as image sources.
    if candidate.is_symlink() or not candidate.is_file():
        raise FileNotFoundError("Gambar tidak ditemukan.")
    if not candidate.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Lokasi gambar tidak valid.")
    return candidate


def _unique_destination(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(2, 10001):
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise ValueError("Terlalu banyak file dengan nama sama.")


def _audit(category: str, action: str, **payload) -> None:
    target = _category_dir(category)
    target.mkdir(parents=True, exist_ok=True)
    record = {"waktu_utc": datetime.now(timezone.utc).isoformat(), "aksi": action, **payload}
    with (target / "dataset_changes.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def list_images(category: str, *, trash: bool = False,
                root: Path = DATASET_DIR) -> list[dict]:
    folder = _category_dir(category, root)
    start = folder / ".trash" if trash else folder
    records = []
    if not start.exists():
        return records
    sections = [start / "train" / "good"]
    test_root = start / "test"
    if test_root.is_dir():
        sections += [p for p in sorted(test_root.iterdir()) if p.is_dir() and not p.is_symlink()]
    for directory in sections:
        if directory.is_symlink() or not directory.is_dir():
            continue
        for path in images_in(directory):
            if path.is_symlink():
                continue
            stat = path.stat()
            section = str(path.parent.relative_to(start)).replace("\\", "/")
            rel = path.relative_to(folder).as_posix()
            records.append({"filename": path.name, "section": section,
                            "label": SECTION_LABELS.get(section, f"Cacat: {section.split('/')[-1]}"),
                            "relative_path": rel, "size_kb": round(stat.st_size / 1024, 1),
                            "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%d-%m-%Y %H:%M")})
    return records


def categories_summary(root: Path = DATASET_DIR) -> list[dict]:
    output = []
    for category in category_names(root):
        samples = list_images(category, root=root)
        normal_train = sum(r["section"] == "train/good" for r in samples)
        normal_test = sum(r["section"] == "test/good" for r in samples)
        defect_test = sum(r["section"].startswith("test/") and r["section"] != "test/good" for r in samples)
        model_exists = (MODEL_DIR / f"{category}_oneclass_svm.joblib").exists()
        output.append({"Kategori": category, "Latih normal": normal_train,
                       "Uji normal": normal_test, "Uji cacat": defect_test,
                       "Total": len(samples), "Model": "Sudah dilatih" if model_exists else "Belum dilatih"})
    return output


def edit_image(category: str, relative_path: str, section: str, new_stem: str,
               root: Path = DATASET_DIR) -> Path:
    if section not in SECTION_LABELS:
        raise ValueError("Pilih salah satu dari tiga jenis label yang disediakan.")
    source = _safe_image(category, relative_path, root=root)
    original = source.name
    new_stem = new_stem.strip()
    if not re.fullmatch(r"[^/\\\x00]{1,120}", new_stem) or new_stem in {".", ".."} or new_stem.startswith("."):
        raise ValueError("Nama baru harus 1–120 karakter tanpa garis miring dan tidak diawali titik.")
    # Since file contents are unchanged, keep the original actual encoding/extension.
    proposed = f"{new_stem}{source.suffix}"
    _validate_filename(proposed)
    folder = _category_dir(category, root)
    destination = folder.joinpath(*section.split("/"), proposed)
    if source == destination:
        return source
    if destination.exists():
        raise FileExistsError("Sudah ada gambar dengan nama tersebut di label tujuan. Ganti nama terlebih dahulu.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)
    if root == DATASET_DIR:
        _audit(category, "edit", from_path=relative_path, to_path=destination.relative_to(folder).as_posix())
    return destination


def trash_image(category: str, relative_path: str, root: Path = DATASET_DIR) -> Path:
    source = _safe_image(category, relative_path, root=root)
    folder = _category_dir(category, root)
    dest = _unique_destination(folder / ".trash" / relative_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    source.rename(dest)
    if root == DATASET_DIR:
        _audit(category, "trash", from_path=relative_path, to_path=dest.relative_to(folder).as_posix())
    return dest


def restore_image(category: str, trash_relative_path: str, root: Path = DATASET_DIR) -> Path:
    source = _safe_image(category, trash_relative_path, trash=True, root=root)
    folder = _category_dir(category, root)
    rel = trash_relative_path.replace("\\", "/").removeprefix(".trash/")
    dest = _unique_destination(folder / rel)
    dest.parent.mkdir(parents=True, exist_ok=True)
    source.rename(dest)
    if root == DATASET_DIR:
        _audit(category, "restore", from_path=trash_relative_path, to_path=dest.relative_to(folder).as_posix())
    return dest


def purge_image(category: str, trash_relative_path: str, root: Path = DATASET_DIR) -> None:
    source = _safe_image(category, trash_relative_path, trash=True, root=root)
    source.unlink()
    if root == DATASET_DIR:
        _audit(category, "purge", file=trash_relative_path)


def rename_category(old: str, new: str, root: Path = DATASET_DIR) -> Path:
    old = clean_category(old)
    new = clean_category(new)
    if old == new:
        raise ValueError("Nama kategori baru masih sama dengan nama lama.")
    old_dir = _category_dir(old, root)
    new_dir = _category_dir(new, root)
    if not old_dir.is_dir():
        raise FileNotFoundError("Kategori yang ingin diubah tidak ditemukan.")
    if new_dir.exists():
        raise FileExistsError("Nama kategori tersebut sudah dipakai.")
    old_dir.rename(new_dir)
    if root == DATASET_DIR:
        old_model = MODEL_DIR / f"{old}_oneclass_svm.joblib"
        new_model = MODEL_DIR / f"{new}_oneclass_svm.joblib"
        old_eval = MODEL_DIR / f"{old}_evaluation.json"
        new_eval = MODEL_DIR / f"{new}_evaluation.json"
        if old_model.exists():
            if new_model.exists():
                # Prevent accidental model overwrite; category folder already moved.
                new_dir.rename(old_dir)
                raise FileExistsError("Model kategori tujuan sudah ada. Perubahan nama dibatalkan.")
            old_model.rename(new_model)
        if old_eval.exists() and not new_eval.exists():
            old_eval.rename(new_eval)
            try:
                metrics = json.loads(new_eval.read_text(encoding="utf-8"))
                metrics["category"] = new
                new_eval.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            except (ValueError, OSError):
                pass
        _audit(new, "rename_category", old=old, new=new)
    return new_dir


def delete_category(category: str, root: Path = DATASET_DIR) -> None:
    category = clean_category(category)
    folder = _category_dir(category, root)
    if not folder.is_dir():
        raise FileNotFoundError("Kategori tidak ditemukan.")
    shutil.rmtree(folder)
    if root == DATASET_DIR:
        for filename in [f"{category}_oneclass_svm.joblib", f"{category}_evaluation.json"]:
            (MODEL_DIR / filename).unlink(missing_ok=True)
