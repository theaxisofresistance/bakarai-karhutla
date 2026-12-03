# BakarAI

Dashboard inference untuk model ST-GNN BakarAI. Tidak ada training ulang.

## Menjalankan aplikasi

Salin tiga file hasil training ke folder ini: `bakarai_stgnn.keras`, `preprocessing.npz`, `grid_metadata.csv`. Ketiganya tidak disertakan dalam paket. Gunakan environment TensorFlow yang sudah bekerja di notebook inference Anda. Instal dependensi dashboard saja:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jika TensorFlow belum ada, instal versi yang kompatibel dengan Python dan perangkat Anda terlebih dahulu. Paket ini sengaja tidak mengubah versi TensorFlow/Keras yang sudah terpasang. Perbaikan konfigurasi model lama dilakukan pada salinan sementara ketika model dibuka; file asli tetap utuh.

Pilih bulan awal dan **Horizon prediksi (bulan)**, klik **Buat prediksi**, lalu pilih halaman di sidebar. Horizon 1 mempertahankan prediksi satu bulan. Horizon 2–24 menggunakan recursive forecasting, disertai grafik tren, pemilih bulan hasil, dan unduhan CSV seluruh bulan. Peta, tabel, dan penjelasan mengikuti bulan hasil yang dipilih.

Pada recursive forecasting, `expected_hotspots` dimasukkan kembali sebagai `fire_count_nh` dalam satuan asli untuk langkah berikutnya. Cuaca, FRP, dan fitur lainnya memakai nilai terakhir per grid sebelum bulan awal (persistence); fitur kalender dihitung ulang setiap bulan. Nilai yang hilang tetap ditangani oleh preprocessing training. Data aktual mulai bulan awal tidak digunakan, termasuk ketika memilih periode historis. Ini adalah skenario dengan asumsi fitur tetap, bukan ramalan cuaca; kesalahan dapat terakumulasi pada horizon panjang. Atribusi menjelaskan input pada langkah yang dipilih, bukan seluruh rantai rekursi.

Peta memerlukan koneksi internet untuk tile peta. Dataset asli diunduh dari `jq5522/aml_indo_fires` di Hugging Face jika path lokal dikosongkan. Data asli berakhir Desember 2025; hasil default adalah Januari 2026. Bulan awal maksimal satu bulan setelah data terakhir; horizon dapat diteruskan melampaui data tersebut tanpa Parquet tambahan.

Faktor risiko dihitung hanya saat diminta karena gradien dapat memakan waktu di CPU. Halaman hubungan antarwilayah dapat digunakan langsung tanpa Integrated Gradients; jika atribusi sudah dihitung pada grid yang sama, tabel juga menampilkan kontribusinya.

Peta menggunakan grid 0,25 derajat, bukan batas gambut atau konsesi sebenarnya. Hotspot VIIRS adalah proksi kebakaran. Attention dan atribusi bukan bukti hubungan kausal. Aplikasi untuk analisis, bukan sistem peringatan resmi.

## Isi folder

- `app.py`: halaman Streamlit.
- `inference.py`: model, preprocessing, prediksi, dan analisis.
- `requirements.txt`: dependensi dashboard (TensorFlow menggunakan instalasi yang sudah ada).

Pengujian logika recursive forecasting (umpan balik, kesetaraan satu langkah, pencegahan kebocoran data masa depan, dan data hilang) dapat dijalankan di environment TensorFlow:

```bash
python -m unittest discover -s tests -v
```
