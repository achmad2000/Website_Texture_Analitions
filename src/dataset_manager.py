"""Impor dataset dari UI dan sumber gambar berlisensi terbuka untuk prototipe lokal.

Catatan: pelabelan hasil pencarian dilakukan manual; jangan menganggap hasil
pencarian sebagai ground-truth. Semua file disimpan sebagai PNG tervalidasi.
"""
from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import re
import socket
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

from .pipeline import DATASET_DIR

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_UNCOMPRESSED_ZIP_BYTES = 200 * 1024 * 1024
MAX_ZIP_FILES = 1000
MAX_PIXELS = 24_000_000
CATEGORIES = {"train/good", "test/good", "test/defect"}
URL_TIMEOUT = (5, 12)
HEADERS = {"User-Agent": "IndustrialTextureInspector/2.0 (academic image search prototype)"}


def clean_category(name: str) -> str:
    name = name.strip().lower().replace(" ", "_")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,48}", name):
        raise ValueError("Kategori harus 1–49 karakter: huruf kecil, angka, underscore, atau tanda minus.")
    return name


def target_path(category: str, section: str, root: Path = DATASET_DIR) -> Path:
    category = clean_category(category)
    if section not in CATEGORIES:
        raise ValueError("Lokasi dataset tidak dikenal.")
    return root / category / section


def _image_to_png(raw: bytes) -> bytes:
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Gambar terlalu besar (maksimal 12 MB per file).")
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.width * opened.height > MAX_PIXELS:
                raise ValueError("Resolusi gambar terlalu besar (maksimal 24 megapiksel).")
            image = ImageOps.exif_transpose(opened).convert("RGB")
            buf = io.BytesIO()
            image.save(buf, format="PNG", optimize=True)
            return buf.getvalue()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Bukan file gambar valid (JPG, JPEG, atau PNG).") from exc


def save_image(category: str, section: str, raw: bytes, root: Path = DATASET_DIR,
               provenance: dict | None = None) -> Path | None:
    """Kembalikan None jika gambar identik sudah ada di kategori ini (hindari kebocoran test)."""
    normalized = _image_to_png(raw)
    sha = hashlib.sha256(normalized).hexdigest()
    folder = target_path(category, section, root)
    category_root = folder.parent.parent
    # folder = <root>/<cat>/<train|test>/<good|defect>
    existing = list(category_root.glob("train/good/*.png"))
    existing += list(category_root.glob("test/*/*.png"))
    for other in existing:
        if hashlib.sha256(other.read_bytes()).hexdigest() == sha:
            return None
    folder.mkdir(parents=True, exist_ok=True)
    # Pastikan kategori bisa dipilih di menu Pelatihan sekalipun test masih kosong.
    for group in CATEGORIES:
        target_path(category, group, root).mkdir(parents=True, exist_ok=True)
    output = folder / f"img_{sha[:20]}.png"
    output.write_bytes(normalized)
    if provenance is not None:
        meta = {"time_utc": datetime.now(timezone.utc).isoformat(), "category": category,
                "section": section, "file": output.name, **provenance}
        meta_path = root / clean_category(category) / "image_sources.jsonl"
        with meta_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(meta, ensure_ascii=False) + "\n")
    return output


def import_uploaded_files(category: str, section: str, uploads: list, root: Path = DATASET_DIR) -> dict:
    tally = {"saved": 0, "duplicate": 0, "failed": []}
    for uploaded in uploads:
        try:
            raw = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
            result = save_image(category, section, raw, root, {"source": "manual-upload", "name": uploaded.name})
            tally["saved" if result else "duplicate"] += 1
        except Exception as exc:
            tally["failed"].append(f"{uploaded.name}: {exc}")
    return tally


def _zip_location(name: str, category: str) -> str | None:
    parts = list(Path(name.replace("\\", "/")).parts)
    if not parts or name.startswith(("/", "\\")) or any(p in ("..", ".") for p in parts):
        return None
    # Dukung ZIP berisi <category>/train/good, dataset/<category>/train/good,
    # dan langsung train/good.
    if parts[0] == "dataset":
        parts = parts[1:]
    if parts and parts[0].lower() == category.lower():
        parts = parts[1:]
    if len(parts) != 3:
        return None
    segment, label, filename = parts
    if segment == "train" and label == "good":
        section = "train/good"
    elif segment == "test" and label == "good":
        section = "test/good"
    elif segment == "test" and label not in ("", ".", ".."):
        # MVTec: test/crack, test/scratch dll semuanya berarti cacat.
        section = "test/defect"
    else:
        return None
    if Path(filename).suffix.lower() not in (".jpg", ".jpeg", ".png"):
        return None
    return section


def import_zip(category: str, archive_bytes: bytes, root: Path = DATASET_DIR) -> dict:
    category = clean_category(category)
    tally = {"saved": 0, "duplicate": 0, "ignored": 0, "failed": []}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        infos = archive.infolist()
        if len(infos) > MAX_ZIP_FILES:
            raise ValueError(f"ZIP berisi lebih dari {MAX_ZIP_FILES} item.")
        if sum(info.file_size for info in infos) > MAX_UNCOMPRESSED_ZIP_BYTES:
            raise ValueError("Total ukuran hasil ekstrak ZIP lebih dari 200 MB.")
        for info in infos:
            if info.is_dir():
                continue
            section = _zip_location(info.filename, category)
            if section is None:
                tally["ignored"] += 1
                continue
            if info.file_size > MAX_IMAGE_BYTES:
                tally["failed"].append(f"{info.filename}: lebih dari 12 MB")
                continue
            try:
                raw = archive.read(info)
                saved = save_image(category, section, raw, root,
                                   {"source": "zip-upload", "name": info.filename})
                tally["saved" if saved else "duplicate"] += 1
            except Exception as exc:
                tally["failed"].append(f"{info.filename}: {exc}")
    return tally


def openverse_search(query: str, page_size: int = 12) -> list[dict]:
    query = query.strip()
    if not query:
        raise ValueError("Tuliskan kata kunci gambar.")
    response = requests.get("https://api.openverse.org/v1/images/",
                            params={"q": query, "page_size": min(page_size, 20), "mature": "false"},
                            headers=HEADERS, timeout=URL_TIMEOUT)
    response.raise_for_status()
    return response.json().get("results", [])


def _validate_public_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Alamat gambar wajib URL HTTPS publik.")
    host = parsed.hostname
    if host in ("localhost", "localhost.localdomain") or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("Alamat jaringan lokal tidak diizinkan.")
    try:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError("Host URL tidak dapat ditemukan.") from exc
    if not addresses:
        raise ValueError("Tidak ditemukan alamat host URL.")
    for entry in addresses:
        ip = ipaddress.ip_address(entry[4][0])
        if not ip.is_global:
            raise ValueError("URL harus berasal dari alamat internet publik.")


def download_public_image(url: str) -> bytes:
    """Unduh URL HTTPS publik dengan batas ukuran dan pemeriksaan setiap redirect."""
    session = requests.Session()
    session.trust_env = False
    try:
        current = url
        for _ in range(4):
            _validate_public_url(current)
            response = session.get(current, headers=HEADERS, timeout=URL_TIMEOUT,
                                   stream=True, allow_redirects=False)
            if response.status_code in (301, 302, 303, 307, 308):
                from urllib.parse import urljoin
                location = response.headers.get("Location")
                response.close()
                if not location:
                    raise ValueError("Redirect gambar tidak punya alamat tujuan.")
                current = urljoin(current, location)
                continue
            try:
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                if content_type and not content_type.startswith("image/"):
                    raise ValueError("URL tidak merujuk ke konten gambar.")
                content_length = int(response.headers.get("Content-Length", "0"))
                if content_length > MAX_IMAGE_BYTES:
                    raise ValueError("Ukuran gambar online melebihi 12 MB.")
                chunks = []
                total = 0
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    total += len(chunk)
                    if total > MAX_IMAGE_BYTES:
                        raise ValueError("Unduhan melebihi batas 12 MB.")
                    chunks.append(chunk)
                data = b"".join(chunks)
                _image_to_png(data)  # Validasi format sebelum disimpan.
                return data
            finally:
                response.close()
        raise ValueError("Terlalu banyak pengalihan URL.")
    finally:
        session.close()
