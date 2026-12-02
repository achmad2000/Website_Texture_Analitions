# Industrial Texture Inspector

**Proyek akademik deteksi anomali tekstur permukaan industri** dengan **DWT 2D (PyWavelets) + energi subband + One-Class SVM (scikit-learn)** dan dashboard **Streamlit**. Bahasa: Python.

> **Perhatian:** hasil adalah prototipe indikatif penelitian, bukan sertifikasi kualitas atau alat inspeksi industri tersertifikasi. Heatmap yang dibuat dari skor patch tidak sama dengan segmentasi pixel-level yang telah divalidasi.

## A. Menjalankan di Windows dengan Visual Studio Code

1. Instal **Python 3.11/3.12** dari https://www.python.org/downloads/ dan **VS Code** dari https://code.visualstudio.com/.
2. Ekstrak ZIP ke folder yang mudah ditemukan, misalnya `D:\Proyek\industrial_anomaly_streamlit`.
3. Buka **VS Code → File → Open Folder** dan pilih folder `industrial_anomaly_streamlit`.
4. Instal extension VS Code **Python** dari Microsoft jika belum ada.
5. Buka terminal VS Code: **Terminal → New Terminal**, kemudian jalankan perintah di bawah satu per satu:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Jika `py` tidak ditemukan, coba `python -m venv .venv` (pastikan Python sudah dipasang dan tersedia di PATH).

Aplikasi biasanya terbuka otomatis di browser pada **http://localhost:8501**. Jika tidak, salin alamat `Local URL` yang ditampilkan oleh terminal.

**Mematikan aplikasi:** tekan `Ctrl+C` di terminal VS Code.

> Anda tidak perlu mengaktifkan (`Activate.ps1`) environment karena semua perintah di atas secara eksplisit memakai interpreter Python di folder `.venv`. Ini juga menghindari masalah Execution Policy PowerShell.

## B. Mencoba tanpa MVTec AD

ZIP sudah berisi dataset kecil **demo_sintetis** (atau tekan tombol *Buat Dataset Demo Sintetis* di halaman Pelatihan Model untuk membuat ulang). Ini adalah citra sintetis buatan skrip, **bukan** gambar MVTec AD, dan hasilnya tidak boleh diklaim sebagai akurasi dataset industri nyata.

1. Di sidebar pilih **Pelatihan Model**.
2. Pilih kategori `demo_sintetis`, wavelet `haar`, level `2`, target false alarm `5%`.
3. Klik **Latih Model** (aplikasi menguji data berlabel secara otomatis setelah training).
4. Pilih **Deteksi Anomali** dan unggah salah satu contoh:
   - Normal: `dataset/demo_sintetis/test/good/000.png`
   - Anomali sintetis: `dataset/demo_sintetis/test/defect/000.png`
5. Klik **Analisis Gambar**. Lihat subband, nilai energi, heatmap, dan laporan PDF.
6. Pilih **Evaluasi & Riwayat** untuk melihat confusion matrix dan ekspor riwayat CSV.

## C. Menggunakan MVTec AD asli

Unduh secara resmi dari https://www.mvtec.com/research-teaching/datasets/mvtec-ad (ikuti lisensinya). Tidak ada file MVTec asli yang disertakan di ZIP ini.

**Disarankan mulai dari kategori tekstur:** `carpet`, `grid`, `leather`, `tile`, atau `wood`.

Contoh struktur folder **setelah ekstraksi dataset asli**:

```text
dataset/
  carpet/
    train/
      good/
        000.png
        ...
    test/
      good/
        ...
      color/
        ...
      cut/
        ...
      hole/
        ...
    ground_truth/
      color/
        ...
      cut/
        ...
      hole/
        ...
```

Cukup salin folder `carpet` ke `dataset/`, kemudian buka ulang halaman Pelatihan Model dan pilih `carpet`.

Program hanya mengambil:
- `train/good/*` untuk pelatihan dan kalibrasi ambang;
- `test/good/*` sebagai label 0 (normal);
- semua subfolder lain di `test/` sebagai label 1 (anomali);
- `ground_truth/` **tidak digunakan otomatis** oleh klasifikasi tingkat gambar. Untuk menampilkan mask referensi, unggah mask manual di halaman Deteksi Anomali.

> Jangan menyalin gambar `test` ke folder `train`. Evaluasi hanya valid bila data uji tidak ikut melatih atau mengkalibrasi model.

## D. Cara kerja algoritma

1. Baca gambar RGB, ubah ke grayscale, resize 256 × 256, normalisasi `[0,1]`.
2. Hitung DWT 2D menggunakan `pywt.wavedec2`, pilih wavelet `haar`, `db2`, atau `sym2`, level 1/2.
3. Fitur setiap subband berupa energi rata-rata: `mean(coefficients ** 2)`.
4. Latih `StandardScaler → OneClassSVM(kernel='rbf', nu=0.05, gamma='scale')` hanya pada 80% gambar normal. Sisa 20% normal digunakan untuk mengkalibrasi skor ambang berdasarkan kuantil target false alarm.
5. Bandingkan margin `decision_function` terhadap threshold hasil validasi. Skor anomali yang ditampilkan = `threshold - margin`, sehingga skor positif dianggap anomali. **Skor bukan persentase keyakinan.**
6. Hitung confusion matrix, accuracy, precision, recall, F1, dan ROC-AUC pada folder test yang belum dilihat model.
7. Untuk heatmap, latih **model kedua** pada sampel patch normal berukuran 32×32 (8×8 per gambar) dengan fitur energi DWT level 1. Heatmap adalah visualisasi perkiraan area abnormal; perlu evaluasi pixel-level sendiri agar dapat dipakai sebagai segmentasi.

## E. Isi folder

```text
industrial_anomaly_streamlit/
├── app.py                 # UI Streamlit (4 halaman)
├── generate_demo.py       # Dataset contoh sintetis, bukan MVTec
├── requirements.txt       # Dependensi Python
├── src/
│   ├── features.py        # Grayscale, DWT, energi dan heatmap patch
│   ├── pipeline.py        # Training, model, inferensi, evaluasi
│   └── history.py         # Riwayat CSV & laporan PDF
├── dataset/               # Tempat MVTec AD dan demo_sintetis
├── models/                # Model .joblib dan evaluasi .json setelah training
├── outputs/               # history.csv setelah prediksi
└── .streamlit/config.toml # Tema dashboard
```

## F. Masalah umum

- **`py` tidak dikenali:** instal Python 3.11/3.12 dan aktifkan opsi *Add python.exe to PATH*, atau gunakan `python`.
- **`No module named streamlit`/`pywt`:** pastikan perintah `pip install -r requirements.txt` sukses dalam environment `.venv`, lalu jalankan dengan `.venv\Scripts\python.exe` seperti contoh.
- **`No dataset found`:** folder kategori harus di `dataset/<nama_kategori>/train/good` dan `dataset/<nama_kategori>/test`, bukan berada di lapisan folder tambahan.
- **Alamat localhost tidak muncul:** periksa error merah di terminal dan jalankan ulang `.\.venv\Scripts\python.exe -m streamlit run app.py`.
- **Model tidak ditemukan:** latih model untuk kategori pilihan dahulu.
- **Angka akurasi demo:** hanya untuk menguji pipeline; bukan bukti kinerja sistem pada material industri nyata.

## G. Referensi

- MVTec AD resmi: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- PyWavelets 2D DWT: https://pywavelets.readthedocs.io/en/stable/ref/2d-dwt-and-idwt.html
- OneClassSVM scikit-learn: https://scikit-learn.org/stable/modules/generated/sklearn.svm.OneClassSVM.html
- Streamlit docs: https://docs.streamlit.io/

Lisensi MVTec AD: **CC BY-NC-SA 4.0**; data aslinya tidak disertakan dalam paket. Pastikan mengikuti lisensi jika digunakan untuk penelitian.
