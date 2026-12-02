"""Dashboard Streamlit: Deteksi Anomali Tekstur Industri (DWT 2D + One-Class SVM)."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote_plus

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.features import band_preview, preprocess, read_rgb, subbands
from src.dataset_manager import (clean_category, download_public_image, import_uploaded_files,
                                 import_zip, openverse_search, save_image, target_path)
from src.dataset_editor import (SECTION_LABELS, categories_summary, delete_category,
                                edit_image, list_images, purge_image, rename_category,
                                restore_image, trash_image)
from src.history import HISTORY_PATH, make_pdf, read_history, save_history
from src.pipeline import DATASET_DIR, MODEL_DIR, category_names, category_paths, fit, images_in, load_model, model_path, predict

st.set_page_config(page_title="Industrial Texture Inspector", page_icon="🔬", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.7rem; max-width: 1250px;}
[data-testid="stMetric"] {padding: 1rem; border: 1px solid #303844; border-radius: 12px;}
.main-title {font-size: 2.05rem; font-weight: 750; margin-bottom: 0.2rem;}
.sub-title {color: #8896a6; margin-bottom: 1.2rem;}
.small-note {color: #8995a1; font-size: 0.83rem;}
</style>
""", unsafe_allow_html=True)


def title(name: str, description: str):
    st.markdown(f'<div class="main-title">{name}</div><div class="sub-title">{description}</div>',
                unsafe_allow_html=True)


def categories_with_models() -> list[str]:
    return [c for c in category_names() if model_path(c).exists()]


def plot_confusion(cm: list[list[int]]):
    fig, ax = plt.subplots(figsize=(5.3, 4.0))
    array = np.asarray(cm)
    ax.imshow(array, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Normal", "Anomali"])
    ax.set_yticks([0, 1], labels=["Normal", "Anomali"])
    ax.set_ylabel("Label sebenarnya")
    ax.set_xlabel("Hasil prediksi")
    for (r, c), value in np.ndenumerate(array):
        ax.text(c, r, str(value), ha="center", va="center",
                color="white" if value > np.max(array) / 2 else "black", fontsize=14)
    fig.tight_layout()
    return fig


with st.sidebar:
    st.markdown("## 🔬 Texture Inspector")
    st.caption("DWT 2D · One-Class SVM")
    page = st.radio("Navigasi", ["Dashboard", "Kelola Dataset", "Pelatihan Model", "Deteksi Anomali", "Evaluasi & Riwayat"],
                    label_visibility="collapsed")
    st.divider()
    st.caption("Dataset MVTec AD / data demo sintetis")
    st.caption("Prototipe akademik — bukan alat inspeksi tersertifikasi.")

if page == "Dashboard":
    title("Industrial Surface Inspection", "Ringkasan deteksi anomali tekstur permukaan industri")
    history = read_history()
    n_normal = int((history["prediksi"] == "NORMAL").sum()) if len(history) else 0
    n_anomaly = int((history["prediksi"] == "ANOMALI").sum()) if len(history) else 0
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total prediksi", len(history))
    col2.metric("Normal", n_normal)
    col3.metric("Anomali", n_anomaly)
    col4.metric("Model tersedia", len(categories_with_models()))
    st.divider()
    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("Mulai menggunakan")
        st.markdown("""
        1. Buka **Kelola Dataset** untuk mengunggah atau mencari gambar secara online.
        2. Buka **Pelatihan Model**, pilih kategori dan tekan **Latih Model**.
        3. Buka **Deteksi Anomali** untuk mengunggah satu gambar JPG/PNG.
        4. Lihat confusion matrix pada **Evaluasi & Riwayat**.
        """)
        st.info("Model bekerja per kategori tekstur. Misalnya, model carpet sebaiknya digunakan untuk gambar carpet.")
    with right:
        st.subheader("Dataset tersedia")
        categories = category_names()
        if not categories:
            st.warning("Belum ada dataset. Gunakan tombol pembuat dataset demo di halaman Pelatihan Model.")
        else:
            for category in categories:
                train, test = category_paths(category)
                n = len(images_in(train))
                status = "✅ Sudah dilatih" if model_path(category).exists() else "⏳ Belum dilatih"
                st.write(f"**{category}** — {n} gambar latih normal · {status}")
    st.subheader("Riwayat terbaru")
    if history.empty:
        st.caption("Belum ada pengujian. Riwayat akan tercatat setelah prediksi.")
    else:
        st.dataframe(history.tail(8).iloc[::-1], use_container_width=True, hide_index=True)

elif page == "Kelola Dataset":
    title("Kelola Dataset", "Lihat, tambah, perbaiki label, dan hapus foto langsung dari website")
    feedback = st.session_state.pop("dataset_feedback", None)
    if feedback:
        st.success(feedback)
    st.subheader("📋 Daftar seluruh kategori dataset")
    summary = categories_summary()
    if summary:
        st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)
    else:
        st.info("Belum ada kategori. Buat kategori baru dan simpan foto pertama di tab Upload Banyak Foto.")
    st.caption("Data di tabel diambil dari folder dataset lokal saat halaman dibuka. ")
    st.info("Satu foto baru bisa langsung **diuji** apabila model untuk kategorinya sudah dilatih. "
            "Untuk objek baru seperti wajan, kumpulkan sejumlah foto **normal** untuk melatih One-Class SVM terlebih dahulu.")

    existing = category_names()
    choose = st.radio("Kategori dataset", ["Gunakan kategori yang ada", "Buat kategori baru"], horizontal=True)
    if choose == "Gunakan kategori yang ada":
        if existing:
            category = st.selectbox("Pilih kategori", existing, key="manage_existing_category")
        else:
            st.warning("Belum ada kategori. Pilih 'Buat kategori baru'.")
            st.stop()
    else:
        requested = st.text_input("Nama kategori baru", placeholder="wajan", key="new_category_name")
        try:
            category = clean_category(requested) if requested else None
        except ValueError as exc:
            category = None
            st.error(str(exc))

    if category:
        train_dir, test_dir = category_paths(category)
        n_train = len(images_in(train_dir))
        n_good = len(images_in(test_dir / "good"))
        n_defect = sum(len(images_in(p)) for p in test_dir.iterdir() if p.is_dir() and p.name != "good") if test_dir.exists() else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("Latih normal", n_train)
        c2.metric("Uji normal", n_good)
        c3.metric("Uji cacat", n_defect)
        if model_path(category).exists():
            st.warning("Kategori ini sudah memiliki model. Jika gambar pelatihan berubah, "
                       "buka **Pelatihan Model** dan latih ulang sebelum deteksi.")

    st.divider()
    tab_manage, tab_upload, tab_zip, tab_online, tab_url = st.tabs([
        "🗂️ Lihat & Edit Dataset", "📂 Upload Banyak Foto", "🗜️ Upload ZIP Dataset",
        "🌐 Cari Gambar Online", "🔗 Impor URL Gambar"
    ])
    sections = ["train/good", "test/good", "test/defect"]
    section_label = SECTION_LABELS

    with tab_manage:
        st.markdown("### Daftar foto dan pengelolaan kategori")
        st.caption("Pilih kategori di atas, kemudian periksa gambar sebelum mengubah label atau menghapusnya. "
                   "Gambar yang dihapus masuk Sampah dan dapat dipulihkan.")
        if not category or not (DATASET_DIR / category).is_dir():
            st.info("Pilih kategori yang sudah ada untuk melihat daftar gambarnya, atau buat kategori baru melalui tab Upload Banyak Foto.")
        else:
            records = list_images(category)
            all_count = len(records)
            st.metric("Jumlah gambar aktif", all_count)
            if not records:
                st.info("Kategori ini belum memiliki gambar. Upload gambar melalui tab di sebelahnya.")
            else:
                filter_group = st.selectbox(
                    "Tampilkan berdasarkan label", ["Semua", *sections, "test/other"],
                    format_func=lambda value: "Semua gambar" if value == "Semua" else (
                        "Cacat jenis lain (MVTec)" if value == "test/other" else section_label.get(value, value)),
                    key="browser_group")
                search_filename = st.text_input("Cari nama file", placeholder="Misalnya: wajan_01", key="browser_search")
                filtered = [r for r in records if (
                    filter_group == "Semua" or r["section"] == filter_group or
                    (filter_group == "test/other" and r["section"].startswith("test/") and
                     r["section"] not in {"test/good", "test/defect"})) and
                    search_filename.lower().strip() in r["filename"].lower()]
                st.caption(f"Menampilkan {len(filtered)} dari {all_count} gambar.")
                if not filtered:
                    st.warning("Tidak ada gambar yang cocok dengan filter/pencarian.")
                else:
                    page_size = 25
                    max_page = max(1, (len(filtered) + page_size - 1) // page_size)
                    current_page = st.number_input("Halaman daftar", min_value=1, max_value=max_page,
                                                   value=1, key="browser_page")
                    shown = filtered[(current_page - 1) * page_size: current_page * page_size]
                    st.dataframe(pd.DataFrame([{
                        "Nama gambar": r["filename"], "Label": r["label"],
                        "Lokasi": r["relative_path"], "Ukuran (KB)": r["size_kb"],
                        "Diubah": r["modified"]} for r in shown]),
                        hide_index=True, use_container_width=True)
                    chosen = st.selectbox("Pilih gambar untuk dilihat / diedit",
                                          [r["relative_path"] for r in shown],
                                          format_func=lambda v: v, key="browser_selected_file")
                    rec = next(r for r in shown if r["relative_path"] == chosen)
                    # Jangan membawa nama/label/konfirmasi dari foto sebelumnya.
                    current_editor_identity = (category, chosen)
                    if st.session_state.get("_last_editor_identity") != current_editor_identity:
                        st.session_state["_last_editor_identity"] = current_editor_identity
                        st.session_state["editor_filename"] = Path(rec["filename"]).stem
                        st.session_state["editor_label"] = rec["section"] if rec["section"] in sections else "test/defect"
                        st.session_state["browser_delete_confirm"] = False
                    image_col, editor_col = st.columns([1, 1.2])
                    with image_col:
                        st.image(str(DATASET_DIR / category / chosen),
                                 caption=f"{rec['filename']} — {rec['label']}", use_container_width=True)
                        st.caption(f"Ukuran: {rec['size_kb']} KB · {rec['modified']}")
                    with editor_col:
                        st.markdown("**✏️ Edit gambar / perbaiki label**")
                        st.caption("Mengubah label akan memindahkan file ke folder yang benar, bukan menyalin duplikat.")
                        with st.form("edit_image_form", clear_on_submit=False):
                            new_section = st.selectbox("Label baru", sections,
                                index=sections.index(rec["section"]) if rec["section"] in sections else 2,
                                format_func=section_label.get, key="editor_label")
                            new_stem = st.text_input("Nama file tanpa ekstensi", value=Path(rec["filename"]).stem,
                                                     key="editor_filename")
                            submitted = st.form_submit_button("💾 Simpan perubahan", type="primary")
                            if submitted:
                                try:
                                    result = edit_image(category, chosen, new_section, new_stem)
                                    st.session_state["dataset_feedback"] = f"Gambar berhasil diperbarui: {result.relative_to(DATASET_DIR).as_posix()}. Jika sudah punya model, latih ulang agar hasil evaluasi sesuai dataset."
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Gagal mengubah gambar: {exc}")
                        st.divider()
                        with st.expander("🗑️ Hapus gambar ini"):
                            st.warning("Foto akan dipindahkan ke Sampah. Model yang sudah dilatih tidak otomatis diperbarui.")
                            delete_confirm = st.checkbox("Saya yakin ingin menghapus foto yang dipilih.",
                                                         key="browser_delete_confirm")
                            if st.button("Hapus dari dataset", disabled=not delete_confirm,
                                         key="browser_delete_button"):
                                try:
                                    trash_image(category, chosen)
                                    st.session_state["dataset_feedback"] = "Gambar dipindahkan ke Sampah. Kamu bisa memulihkannya kapan saja."
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Gagal menghapus gambar: {exc}")

            st.divider()
            with st.expander("♻️ Sampah dan pemulihan gambar"):
                trashed = list_images(category, trash=True)
                st.caption(f"Ada {len(trashed)} gambar di Sampah untuk kategori {category}.")
                if trashed:
                    removed_path = st.selectbox("Pilih gambar di Sampah", [r["relative_path"] for r in trashed],
                                               key="trash_selected")
                    st.image(str(DATASET_DIR / category / removed_path), width=270)
                    if st.session_state.get("_last_trashed_identity") != (category, removed_path):
                        st.session_state["_last_trashed_identity"] = (category, removed_path)
                        st.session_state["purge_confirm"] = False
                    restore_col, purge_col = st.columns(2)
                    with restore_col:
                        if st.button("↩️ Pulihkan", key="restore_img"):
                            try:
                                dest = restore_image(category, removed_path)
                                st.session_state["dataset_feedback"] = f"Foto dipulihkan: {dest.name}"
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Gagal memulihkan: {exc}")
                    with purge_col:
                        purge_confirm = st.checkbox("Hapus permanen", key="purge_confirm")
                        if st.button("Hapus permanen", disabled=not purge_confirm, key="purge_img"):
                            try:
                                purge_image(category, removed_path)
                                st.session_state["dataset_feedback"] = "Foto di Sampah dihapus secara permanen."
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Gagal menghapus permanen: {exc}")
                else:
                    st.info("Sampah masih kosong.")

            with st.expander("⚙️ Ubah nama atau hapus seluruh kategori"):
                if st.session_state.get("_last_category_editor") != category:
                    st.session_state["_last_category_editor"] = category
                    st.session_state["rename_dataset_name"] = category
                    st.session_state["delete_category_name"] = ""
                    st.session_state["delete_category_confirm"] = False
                st.markdown("**Ubah nama kategori**")
                new_category_name = st.text_input("Nama kategori baru", value=category,
                                                  key="rename_dataset_name")
                if st.button("Simpan nama kategori", key="rename_category_button"):
                    try:
                        rename_category(category, new_category_name)
                        st.session_state["dataset_feedback"] = (
                            f"Kategori '{category}' diganti menjadi '{clean_category(new_category_name)}'. "
                            "Model yang sudah ada ikut dipindah. Periksa kembali label dan evaluasinya.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal mengganti nama kategori: {exc}")
                st.divider()
                st.error("**Hapus seluruh kategori:** ini menghapus semua foto aktif, foto di Sampah, "
                         "dan model serta laporan evaluasi kategori tersebut. Tidak bisa dipulihkan dari aplikasi.")
                delete_category_text = st.text_input(f"Ketik tepat '{category}' untuk mengonfirmasi",
                                                     key="delete_category_name")
                delete_category_confirm = st.checkbox("Saya mengerti semua data kategori ini akan terhapus permanen.",
                                                     key="delete_category_confirm")
                if st.button("🗑️ Hapus kategori secara permanen", type="secondary",
                             disabled=(delete_category_text != category or not delete_category_confirm),
                             key="delete_category_button"):
                    try:
                        delete_category(category)
                        st.session_state["dataset_feedback"] = f"Kategori '{category}' dihapus. Riwayat prediksi lama tetap disimpan."
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal menghapus kategori: {exc}")

    with tab_upload:
        st.markdown("**Pilih tujuan gambar.** Gambar yang dikirim dari sini otomatis tersimpan di folder kategori yang benar.")
        group = st.selectbox("Masukkan gambar sebagai", sections, format_func=section_label.get, key="batch_group")
        uploads = st.file_uploader("Pilih beberapa foto sekaligus", type=["jpg", "jpeg", "png"],
                                   accept_multiple_files=True, key="batch_upload")
        if st.button("Simpan foto ke dataset", type="primary", disabled=not category or not uploads, key="batch_save"):
            tally = import_uploaded_files(category, group, uploads)
            st.success(f"Berhasil disimpan {tally['saved']} foto. Duplikat dilewati: {tally['duplicate']}.")
            for message in tally["failed"][:8]:
                st.warning(message)
            if tally["saved"]:
                st.info("Setelah menambahkan foto, buka **Pelatihan Model** dan latih ulang modelnya.")

    with tab_zip:
        st.markdown("Upload satu file ZIP dengan isi `train/good`, `test/good`, dan `test/defect`. "
                    "Struktur MVTec seperti `tile/test/crack/` juga didukung dan diklasifikasi sebagai cacat.")
        archive = st.file_uploader("File ZIP dataset", type=["zip"], key="zip_dataset_upload")
        if st.button("Impor ZIP", type="primary", disabled=not category or not archive, key="zip_save"):
            try:
                with st.spinner("Memeriksa ZIP dan menyimpan gambar... "):
                    tally = import_zip(category, archive.getvalue())
                st.success(f"Tersimpan: {tally['saved']} · Duplikat: {tally['duplicate']} · "
                           f"Diabaikan: {tally['ignored']}")
                if tally["failed"]:
                    st.warning("Beberapa file dilewati: " + "; ".join(tally["failed"][:5]))
                st.info("Lanjut ke **Pelatihan Model** untuk melatih atau memperbarui model.")
            except Exception as exc:
                st.error(f"Gagal impor ZIP: {exc}")

    with tab_online:
        st.markdown("Cari foto berlisensi terbuka dari **Openverse** langsung di aplikasi. "
                    "Pilih gambar secara manual dan tentukan labelnya. Nama hasil pencarian **bukan bukti** normal/cacat.")
        query = st.text_input("Kata kunci (gunakan bahasa Inggris agar lebih banyak hasil)",
                              placeholder="scratched frying pan inside", key="image_query")
        st.link_button("Buka pencarian Google Images (referensi)",
                       f"https://www.google.com/search?tbm=isch&q={quote_plus(query or 'industrial surface defect')}" )
        if st.button("Cari dari Openverse", disabled=not query.strip(), key="search_openverse"):
            try:
                with st.spinner("Mencari gambar berlisensi terbuka..."):
                    st.session_state["online_images"] = openverse_search(query)
                    st.session_state["online_query"] = query
            except Exception as exc:
                st.session_state["online_images"] = []
                st.error(f"Pencarian gagal: {exc}. Cek koneksi internet atau batas akses Openverse.")
        results = st.session_state.get("online_images", [])
        if results:
            st.caption(f"{len(results)} hasil untuk '{st.session_state.get('online_query', '')}'. "
                       "Periksa detail dan lisensi di halaman sumber sebelum memilih.")
            cols = st.columns(3)
            for idx, item in enumerate(results):
                with cols[idx % 3]:
                    thumb = item.get("thumbnail")
                    if thumb:
                        try:
                            st.image(thumb, use_container_width=True)
                        except Exception:
                            st.caption("Pratinjau tidak tersedia")
                    st.caption(f"{idx + 1}. {(item.get('title') or 'Tanpa judul')[:65]}")
                    st.caption(f"Lisensi: {item.get('license', '?')} · {item.get('creator', 'Tidak diketahui')}")
                    if item.get("foreign_landing_url"):
                        st.markdown(f"[Periksa sumber dan lisensi]({item['foreign_landing_url']})")
            chosen = st.multiselect("Pilih nomor foto yang akan diimpor", options=list(range(len(results))),
                                    format_func=lambda i: f"{i+1}. {(results[i].get('title') or 'Tanpa judul')[:55]}",
                                    key="chosen_online_images")
            label = st.selectbox("Label untuk gambar terpilih", sections, format_func=section_label.get,
                                 key="online_label")
            confirmed = st.checkbox("Saya sudah memeriksa bahwa isi foto sesuai label dan penggunaan "
                                    "gambarnya mematuhi lisensi sumber.", key="online_confirmed")
            if st.button("Impor gambar yang dipilih", type="primary", key="online_import",
                         disabled=not category or not chosen or not confirmed):
                ok, duplicate, failures = 0, 0, []
                with st.spinner("Mengunduh dan memvalidasi gambar pilihan..."):
                    for idx in chosen:
                        item = results[idx]
                        try:
                            raw = download_public_image(item["url"])
                            path = save_image(category, label, raw,
                                              provenance={"source": "openverse", "title": item.get("title"),
                                                          "license": item.get("license"),
                                                          "license_url": item.get("license_url"),
                                                          "creator": item.get("creator"),
                                                          "source_url": item.get("foreign_landing_url"),
                                                          "image_url": item.get("url")})
                            ok += bool(path)
                            duplicate += not bool(path)
                        except Exception as exc:
                            failures.append(f"Gambar {idx+1}: {exc}")
                if ok:
                    st.success(f"Berhasil impor {ok} gambar ke {category}/{label}. Duplikat: {duplicate}.")
                    st.info("Selanjutnya masuk ke **Pelatihan Model** untuk melatih atau melatih ulang.")
                for problem in failures[:8]:
                    st.warning(problem)
        elif st.session_state.get("online_query"):
            st.info("Tidak ada hasil. Coba kata kunci lain.")
        st.caption("Openverse bukan Google Images. API Google Custom Search tidak lagi menerima pelanggan baru; "
                   "tautan Google di atas hanya untuk mencari referensi secara manual.")

    with tab_url:
        st.markdown("Bila menemukan **tautan langsung file gambar** dari situs lain, tempel di sini. "
                    "URL halaman Google Images bukan URL langsung ke file JPG/PNG.")
        url = st.text_input("URL HTTPS gambar", placeholder="https://example.org/gambar.jpg", key="direct_image_url")
        url_group = st.selectbox("Label gambar URL", sections, format_func=section_label.get, key="url_group")
        verified = st.checkbox("Saya memastikan hak penggunaan dan label gambar sudah benar.", key="url_confirm")
        if st.button("Ambil dan simpan gambar URL", type="primary", key="url_import",
                     disabled=not category or not url or not verified):
            try:
                raw = download_public_image(url)
                path = save_image(category, url_group, raw,
                                  provenance={"source": "direct-url", "image_url": url})
                if path:
                    st.success(f"Gambar berhasil disimpan di {category}/{url_group}.")
                    st.info("Latih ulang model jika data pelatihan berubah.")
                else:
                    st.info("Gambar identik sudah ada di dataset kategori ini.")
            except Exception as exc:
                st.error(f"Gagal mengambil gambar: {exc}")

elif page == "Pelatihan Model":
    title("Pelatihan Model", "Melatih One-Class SVM dari energi subband DWT pada gambar normal")
    st.caption("Dataset bisa ditambahkan lewat menu **Kelola Dataset** — tidak perlu membuka folder di VS Code.")
    st.markdown("**Belum punya dataset?** Klik tombol di bawah untuk membuat gambar sintetis yang hanya digunakan untuk mengetes alur aplikasi.")
    if st.button("Buat Dataset Demo Sintetis", type="secondary"):
        from generate_demo import generate
        output = generate()
        st.success(f"Dataset demo dibuat di: {output.relative_to(DATASET_DIR.parent)}. Data demo bukan MVTec AD.")
    categories = category_names()
    if not categories:
        st.warning("Dataset belum ditemukan. Buat data demo, atau salin kategori MVTec ke folder `dataset/`.")
        st.stop()
    category = st.selectbox("Pilih kategori dataset", categories)
    train_dir, test_dir = category_paths(category)
    n_train = len(images_in(train_dir))
    n_test = sum(len(images_in(p)) for p in test_dir.iterdir() if p.is_dir()) if test_dir.exists() else 0
    m1, m2 = st.columns(2)
    m1.metric("Gambar latih normal", n_train)
    m2.metric("Gambar uji berlabel", n_test)
    a, b, c = st.columns(3)
    with a:
        wavelet = st.selectbox("Wavelet", ["haar", "db2", "sym2"])
    with b:
        level = st.selectbox("Level DWT", [1, 2], index=1)
    with c:
        far = st.slider("Target false alarm validasi (%)", min_value=1, max_value=20, value=5)
    st.caption("80% gambar normal digunakan untuk training; 20% sisanya untuk kalibrasi ambang. "
               "Data test tidak digunakan dalam training/kalibrasi.")
    if st.button("🚀 Latih Model", type="primary"):
        try:
            with st.spinner("Menghitung fitur DWT, melatih SVM, dan mengevaluasi data test..."):
                artifact, metrics = fit(category, wavelet=wavelet, level=level, false_alarm_rate=far / 100)
            st.success(f"Model berhasil disimpan: models/{category}_oneclass_svm.joblib")
            st.session_state["trained_metrics"] = metrics
        except Exception as error:
            st.error(f"Pelatihan gagal: {error}")
    metrics = st.session_state.get("trained_metrics")
    if metrics and metrics.get("category") == category:
        st.subheader("Ringkasan evaluasi data uji")
        cols = st.columns(4)
        for col, (name, key) in zip(cols, [("Accuracy", "accuracy"), ("Precision", "precision"),
                                          ("Recall", "recall"), ("F1-Score", "f1")]):
            value = metrics[key]
            col.metric(name, f"{value:.1%}" if value is not None else "—")
        st.caption("Angka di atas adalah hasil aktual dari dataset yang dipilih, bukan klaim performa MVTec secara umum.")

elif page == "Deteksi Anomali":
    title("Deteksi Anomali", "Unggah gambar dan lihat hasil prediksi serta visualisasi subband DWT")
    trained = categories_with_models()
    if not trained:
        st.warning("Belum ada model. Buka Pelatihan Model dan latih model terlebih dahulu.")
        st.stop()
    category = st.selectbox("Kategori model", trained)
    image_file = st.file_uploader("Unggah gambar JPG atau PNG", type=["jpg", "jpeg", "png"])
    mask_file = st.file_uploader("Mask ground truth (opsional, untuk pembanding saja)", type=["png", "jpg", "jpeg"])
    if image_file:
        try:
            rgb = read_rgb(image_file.getvalue())
        except Exception as error:
            st.error(f"Gambar tidak bisa dibaca: {error}")
            st.stop()
        st.image(rgb, caption="Gambar asli", width=360)
        if st.button("🔎 Analisis Gambar", type="primary"):
            try:
                artifact = load_model(category)
                with st.spinner("Memproses gambar..."):
                    result = predict(artifact, rgb)
                st.session_state["last_result"] = dict(
                    filename=image_file.name, category=category,
                    data_hash=hash(image_file.getvalue()), result=result, rgb=rgb,
                    wavelet=artifact["wavelet"], level=artifact["level"])
                save_history(category, image_file.name, result)
            except Exception as error:
                st.error(f"Deteksi gagal: {error}")
        current = st.session_state.get("last_result")
        if current and (current["filename"], current["category"], current["data_hash"]) == (
                image_file.name, category, hash(image_file.getvalue())):
            pred = current["result"]
            if pred["prediction"]:
                st.error(f"⚠️ HASIL: ANOMALI — Skor relatif terhadap ambang: {pred['score']:+.5f}")
            else:
                st.success(f"✅ HASIL: NORMAL — Skor relatif terhadap ambang: {pred['score']:+.5f}")
            st.caption("Skor > 0 berarti anomali. Ini bukan probabilitas maupun persentase keyakinan model.")
            tab1, tab2, tab3 = st.tabs(["DWT & Energi", "Heatmap Patch", "Laporan"])
            with tab1:
                gray = preprocess(rgb)
                bands = subbands(gray, current["wavelet"], current["level"])
                st.image((gray * 255).astype(np.uint8), caption="Grayscale + resize 256×256", width=280)
                cols = st.columns(4)
                for idx, (name, array) in enumerate(bands.items()):
                    with cols[idx % 4]:
                        st.image(band_preview(array), caption=name, use_container_width=True)
                df_energies = pd.DataFrame({"Subband": list(pred["energies"]),
                                            "Energi": list(pred["energies"].values())})
                st.dataframe(df_energies, hide_index=True, use_container_width=True)
            with tab2:
                st.warning("Heatmap menggunakan model patch terpisah (8×8 patch). "
                           "Ini visualisasi indikatif, **bukan** segmentasi pixel-level tervalidasi.")
                cols = st.columns(2)
                cols[0].image(pred["overlay"], caption="Overlay skor anomali patch", use_container_width=True)
                cols[1].image(pred["patch_mask"], caption="Mask indikatif patch", use_container_width=True)
                if mask_file:
                    try:
                        gt = read_rgb(mask_file.getvalue())
                        st.image(gt, caption="Mask ground truth unggahan (referensi saja)", width=330)
                    except Exception as error:
                        st.warning(f"Mask gagal dibaca: {error}")
            with tab3:
                st.json({"kategori": category, "filename": image_file.name,
                         "prediksi": "ANOMALI" if pred["prediction"] else "NORMAL",
                         "skor_anomali": round(pred["score"], 6),
                         "energi_subband": pred["energies"]})
                st.download_button("⬇️ Unduh laporan PDF", data=make_pdf(category, image_file.name, pred),
                                   file_name="laporan_anomali.pdf", mime="application/pdf")
    else:
        st.info("Pilih gambar terlebih dahulu. Gunakan kategori model yang sesuai dengan material gambar.")

elif page == "Evaluasi & Riwayat":
    title("Evaluasi Model & Riwayat", "Confusion matrix, performa uji, dan arsip hasil deteksi")
    trained = categories_with_models()
    if trained:
        category = st.selectbox("Kategori model evaluasi", trained)
        eval_path = MODEL_DIR / f"{category}_evaluation.json"
        if eval_path.exists():
            metrics = json.loads(eval_path.read_text(encoding="utf-8"))
            st.markdown(f"**Jumlah data uji:** {metrics['test_count']} "
                        f"(normal: {metrics['support_good']}, anomali: {metrics['support_anomaly']})")
            if metrics.get("confusion_matrix") is not None:
                a, b = st.columns([1.1, 1])
                with a:
                    fig = plot_confusion(metrics["confusion_matrix"])
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)
                with b:
                    for name, key in [("Accuracy", "accuracy"), ("Precision (anomali)", "precision"),
                                      ("Recall (anomali)", "recall"), ("F1-Score (anomali)", "f1"),
                                      ("ROC-AUC", "roc_auc")]:
                        val = metrics[key]
                        st.metric(name, f"{val:.3f}" if val is not None else "Tidak tersedia")
            else:
                st.warning("Tidak ada gambar di folder test untuk evaluasi.")
            st.caption("Metode unsupervised novelty detection: training pada normal, evaluasi pada test terpisah.")
        else:
            st.warning("File evaluasi belum ditemukan.")
    else:
        st.info("Belum ada model untuk dievaluasi.")
    st.divider()
    st.subheader("Riwayat prediksi manual")
    history = read_history()
    if history.empty:
        st.info("Belum ada riwayat.")
    else:
        st.dataframe(history.iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Ekspor Riwayat CSV", data=HISTORY_PATH.read_bytes(),
                           file_name="riwayat_deteksi.csv", mime="text/csv")
