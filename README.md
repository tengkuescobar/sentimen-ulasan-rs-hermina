# Dashboard Analisis Sentimen Ulasan Pasien — RS Hermina Daan Mogot

Prototipe aplikasi web **Streamlit** untuk analisis sentimen ulasan Google Maps **RS Hermina Daan Mogot** menggunakan model **IndoBERT** (*fine-tuned* `indobenchmark/indobert-base-p1`) dari artefak handover penelitian (`hermina_handover_bundle/`).

## Fitur Utama

1. **Integrasi Model IndoBERT Terpilih (`indobert_aug_seed2026`)**:
   - Memuat model dari `hermina_handover_bundle/saved_model/selected_model/` (dengan fallback ekstraksi otomatis jika tersedia `hermina_handover_bundle.zip`) dan di-cache satu kali menggunakan `@st.cache_resource`.
   - Model dipilih berdasarkan rata-rata *Validation Macro F1* tertinggi antar-seed, tanpa menggunakan *test set* saat pemilihan.
2. **Integrasi Langsung `src/inference.py`**:
   - Menggunakan fungsi `load_predictor`, `predict_sentiment`, dan `normalize_text` dari `hermina_handover_bundle/src/inference.py` untuk normalisasi singkatan informal Bahasa Indonesia dan inferensi 3 kelas sentimen.
3. **Analisis Ulasan (Tunggal)**:
   - Input ulasan pasien dengan tombol contoh cepat (*Positif*, *Netral*, *Negatif*, *Campuran*), indikator status proses/validasi, serta riwayat sesi.
   - Menampilkan sentimen utama (**Positif**, **Netral**, atau **Negatif**), skor *confidence*, probabilitas masing-masing kelas dalam kartu dan grafik batang horizontal, penjelasan singkat cara membaca hasil, serta detail teknis pra-pemrosesan dan output mentah dalam expander.
4. **Analisis Batch**:
   - Mendukung tempel banyak ulasan per baris, unggah file CSV (minimal 1 kolom teks ulasan, hingga 200 baris per batch), atau sampel uji dari `Review_Hermina.csv`.
   - Menampilkan ringkasan hasil batch (terpisah dari statistik dataset penelitian), grafik distribusi batang & donat, sebaran *confidence*, tabel hasil yang dapat difilter, serta tombol **Unduh Hasil CSV**.
5. **Dataset & Evaluasi**:
   - Menyajikan 5 bagian terstruktur langsung dari artefak penelitian: **Ringkasan Dataset** (3.843 ulasan bersih dari 5.000 mentah), **Distribusi Sentimen**, **Pembagian Data** (`Train 70% / Validation 15% / Test 15%`), **Evaluasi Model Aktif** (`n = 577`, termasuk *confusion matrix* dan metrik per kelas), serta **Perbandingan Model** baseline BiLSTM vs IndoBERT (rata-rata ± SD pada 3 seed: `42`, `123`, `2026`), ditambah *Token Occlusion Explainability* dan galeri grafik penelitian.

## Struktur Proyek

```text
UAS/
├── app.py                          # Aplikasi utama Streamlit
├── bundle_loader.py                # Loader artefak handover & integrasi inference.py
├── requirements.txt                # Daftar dependency Python
├── README.md                       # Dokumentasi proyek
├── .gitignore                      # Filter file cache/duplikat untuk Git
├── .gitattributes                  # Konfigurasi Git LFS untuk file *.safetensors
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema & server Streamlit
├── deeplearning-tubes.ipynb        # Notebook penelitian lengkap (training & evaluasi)
├── Review_Hermina.csv              # Dataset mentah ulasan Google Maps RS Hermina
└── hermina_handover_bundle/        # Artefak lengkap hasil penelitian
    ├── src/inference.py            # Modul inferensi & normalisasi teks
    ├── saved_model/selected_model/ # Checkpoint IndoBERT (model.safetensors via Git LFS + tokenizer)
    ├── results/                    # Tabel metrik, split manifest, prediksi test, explainability
    ├── figures/                    # Grafik eksperimen hasil penelitian
    └── configs/                    # Konfigurasi eksperimen, lexicon normalisasi, label mapping
```

## Cara Menjalankan Aplikasi

> **Catatan Git LFS:** File bobot model `model.safetensors` (~475 MB) disimpan menggunakan **Git LFS**. Pastikan Git LFS terpasang sebelum melakukan `git clone`.

1. **Clone repositori:**
   ```bash
   git lfs install
   git clone https://github.com/tengkuescobar/sentimen-ulasan-rs-hermina.git
   cd sentimen-ulasan-rs-hermina
   ```
2. **Pasang dependency (Python 3.11+ disarankan):**
   ```bash
   pip install -r requirements.txt
   ```
3. **Jalankan aplikasi Streamlit:**
   ```bash
   python -m streamlit run app.py
   ```
4. Buka alamat lokal yang ditampilkan di terminal (`http://localhost:8501`).

## Ringkasan Evaluasi Model Aktif (`indobert_aug_seed2026`)

| Metrik | Nilai pada Data Uji (`n = 577`) |
| --- | --- |
| Accuracy | **95,32%** |
| Macro F1-Score | **0,7146** |
| Weighted F1-Score | **0,9565** |
| F1 Positif (`n = 468`) | **0,9882** |
| F1 Negatif (`n = 97`) | **0,8889** |
| F1 Netral (`n = 12`) | **0,2667** |

## Catatan Akademik & Keterbatasan

- Skor *confidence* adalah probabilitas softmax kelas tertinggi dari model, bukan jaminan kebenaran absolut.
- Pada tahap penyusunan dataset penelitian, label sentimen menggunakan rating bintang Google Maps sebagai pendekatan awal (`1–2 = Negatif`, `3 = Netral`, `4–5 = Positif`), namun model hanya memprediksi kategori sentimen dari teks, bukan angka rating.
- Kelas **Netral** merupakan kelas minoritas (`2,08%` dari dataset bersih), sehingga ulasan bernuansa campuran atau netral masih memiliki tingkat ketidakpastian lebih tinggi.
