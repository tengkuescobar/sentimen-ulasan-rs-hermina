# Handover — RS Hermina Daan Mogot Sentiment Model

## Isi
- `saved_model/selected_model/`: model terpilih berdasarkan rata-rata Validation Macro F1 antar-seed.
- `src/inference.py`: fungsi pemuatan dan inferensi.
- `results/`: metrik per-seed, Mean ± SD, prediksi test, misklasifikasi, confusion matrix.
- `figures/`: grafik eksperimen dan explainability.

## Pemakaian
```python
from inference import load_predictor
predictor = load_predictor("saved_model/selected_model")
result = predictor.predict("Pelayanan perawat ramah, tetapi antrean pendaftaran lama.")
print(result)
```

Untuk Streamlit, muat `predictor` satu kali saat aplikasi mulai (misalnya dengan `st.cache_resource`), lalu panggil `predictor.predict(teks)`.

## Catatan
- `confidence` merupakan probabilitas kelas tertinggi, bukan jaminan kebenaran.
- Model dilatih pada ulasan RS Hermina Daan Mogot; generalisasi ke rumah sakit lain belum dijamin.
- Pastikan dependency `torch`, `transformers`, dan `safetensors` tersedia.
