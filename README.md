# Penggaris Digital (Streamlit)

Aplikasi untuk mengukur panjang benda dari satu foto, memakai koin Rp1.000 sebagai acuan skala.
Tampilan bertema hijau alas potong (cutting mat) dengan penanda kuning kuningan.

## Isi folder

- `app.py` : aplikasi (pipeline pengukuran + tampilan)
- `requirements.txt` : daftar paket
- `.streamlit/config.toml` : tema warna dan batas unggah 25 MB (jangan dihapus)

## Menjalankan secara lokal (Windows Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru.
2. Unggah `app.py`, `requirements.txt`, dan folder `.streamlit/` ke root repository.
3. Di Streamlit Community Cloud, pilih repository, branch, dan file utama `app.py`.
4. Klik Deploy.

Font (Bricolage Grotesque dan Public Sans) dimuat dari Google Fonts. Tanpa internet, aplikasi tetap jalan
dengan font bawaan sistem.

## Metode (sama dengan notebook, konfigurasi "Ablasi 2 - Tanpa Morfologi")

- Grayscale, CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`), Gaussian blur 9x9
- Adaptive thresholding Gaussian (`blockSize=101`, `C=11`), tanpa morfologi Opening-Closing
- Kontur eksternal; kandidat koin disaring dengan radius relatif, circularity, fill ratio,
  dan pemeriksaan posisi terhadap kontur yang lebih besar
- Kalibrasi dari diameter koin (nilai awal 24,1 mm, bisa diubah di sidebar)
- Panjang benda = sisi terpanjang `minAreaRect`

Hasil uji pada 30 foto (dari notebook): 27 terdeteksi, MAE 10,49 mm, MAPE 8,45%.
Angka tersebut ditampilkan di tab "Hasil uji" sebagai data tetap; aplikasi tidak menghitung MAE/MAPE.
