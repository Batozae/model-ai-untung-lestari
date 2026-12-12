# Untung Lestari AI

Layanan AI untuk UD Untung Lestari, usaha penggilingan padi milik Mas Eko Junas. Layanan ini membantu membandingkan pengepul gabah: mana yang biayanya paling hemat untuk menghasilkan padi pecah kulit. Hasilnya dijelaskan dalam bahasa sehari-hari.

> Semua angka di sistem ini berasal dari data simulasi (data buatan). Model tidak dilatih dari catatan asli UD Untung Lestari. Jadi hasilnya menunjukkan cara kerja sistem, bukan fakta tentang pengepul yang sebenarnya.

## 1. Masalah yang diselesaikan

UD Untung Lestari membeli gabah basah dari beberapa pengepul, mengeringkannya, menggilingnya jadi padi pecah kulit, lalu menjualnya ke pabrik. Pencatatannya masih manual, sehingga sulit menjawab satu pertanyaan: pengepul mana yang paling hemat?

Dua hal di sini saling tarik. Pengepul yang menawar lebih mahal biasanya memberi gabah dengan rendemen lebih tinggi. Rendemen adalah jumlah padi pecah kulit yang didapat dari gabah. Rendemen 66% artinya 100 kg gabah menghasilkan sekitar 66 kg padi pecah kulit. Kalau hanya melihat rendemen, pengepul yang paling mahal akan tampak terbaik. Kalau hanya melihat harga, pengepul dengan hasil giling buruk akan tampak terbaik. Karena itu yang dibandingkan adalah:

**biaya per kg padi pecah kulit = harga beli gabah per kg ÷ rendemen**

Makin kecil angkanya, makin hemat.

Model bertugas memperkirakan rendemen dari dua hal: siapa pengepulnya dan berapa harga belinya. Dari perkiraan itu, biaya per kg dihitung. Ada dua cara memakainya:

- **Mode 1:** peringkat pengepul memakai harga yang biasa mereka tawarkan. Pengguna tidak perlu mengisi apa pun.
- **Mode 2:** pengguna mengisi harga tawaran hari ini dari tiap pengepul, lalu sistem menghitung ulang peringkatnya.

Ukuran biaya per kg ini usulan tim. Belum ditanyakan ke Mas Eko.

## 2. Data dan sumber

Data asli UD Untung Lestari tidak ada di repository ini dan tidak dipakai sama sekali. Jumlahnya terlalu sedikit (sekitar 93 nota yang layak, dalam kira-kira 2,5 bulan) dan memuat nama pengepul sungguhan.

Sistem memakai data sintetis yang dibuat tim Data Science lewat notebook `Data_Sintetis_UD_Untung_Lestari.ipynb`.

| Hal          | Isi                                                                                                         |
| ------------ | ----------------------------------------------------------------------------------------------------------- |
| File         | `data/processed/dataset_sintetis_rendemen.csv`                                                              |
| Ukuran       | 2.000 nota, 8 pengepul bernama fiktif, 231 sampai 293 nota per pengepul                                     |
| Periode      | 1 Januari sampai 31 Desember 2025 (tanggal buatan)                                                          |
| Bisa diulang | seed 20261207. Dua kali dijalankan menghasilkan CSV yang sama persis (dibuktikan dengan SHA256 di notebook) |
| Pembagian    | menurut tanggal: latih 1.364 nota, validasi 328, uji 308 (kolom `split`)                                    |

**Cara data dibuat.** Rendemen dihitung dari angka dasar 0,667, ditambah pengaruh harga (0,7 poin persen untuk tiap Rp100 di atas harga biasa pengepul itu), ditambah ciri tetap tiap pengepul, ditambah gangguan acak. Oven dan berat gabah sengaja dibuat tidak berpengaruh. Harga beli dibuat dari harga rata-rata pengepul, pergeseran mingguan, dan gangguan harian.

**Asal angka.** Rata-rata dan sebaran harga beli, berat, rendemen, pengaruh harga, dan proporsi oven disesuaikan dengan ringkasan statistik data asli. Tidak ada baris atau nama asli yang disalin. Pergeseran mingguan, jumlah pengepul, dan pola hari kerja adalah asumsi. Daftar lengkapnya ada di notebook, di kolom `asal`.

**Keterbatasan yang harus dibaca bersama hasilnya:**

- Pola di data ditanam oleh pembuat data. Model yang bagus di sini hanya berarti ia berhasil menemukan aturan itu. Itu belum membuktikan ia akan akurat di usaha nyata.
- Ciri tiap pengepul diundi secara acak dari seed. Siapa yang tampak paling hemat ditentukan undian itu, bukan kenyataan.
- Dengan seed ini, pengepul yang harga rata-ratanya lebih tinggi kebetulan juga punya rendemen lebih tinggi (korelasi 0,90, dari hanya 8 pengepul). Itu kebetulan, bukan aturan.
- Sebaran berat gabah di data buatan lebih sempit daripada data asli. Jangan dipakai untuk menilai seberapa sering nota yang sangat besar muncul.

## 3. Preprocessing

Data diolah seperti ini sebelum masuk ke model:

- Data dicek saat dimuat: tidak boleh ada nilai kosong, dan hanya baris dengan `sumber = "Sintetis"` yang diterima.
- Nama pengepul diubah menjadi kolom 0/1 (one-hot encoding). Pengepul yang tidak dikenal diabaikan.
- Harga beli diubah ke skala yang sama (standarisasi).

**Fitur yang dipakai:** `pengepul` dan `harga_beli_kg`.

**Kolom yang tidak dipakai:**

- `hasil_kg`: sudah mengandung jawabannya, karena rendemen = hasil ÷ berat.
- `harga_jual_kg`: baru diketahui setelah transaksi selesai, dan tidak ikut menentukan rendemen.
- `tanggal`, `hari_ke`, `minggu_ke`: hanya dipakai untuk membagi data.
- `id_nota`, `sumber`, `split`: bukan informasi yang membantu perkiraan.
- `oven` dan `berat_kg`: sudah dicoba di perbandingan model dan tidak membuat perkiraan lebih akurat.

## 4. Model dan perbandingan

Ukuran yang dipakai adalah MAE: rata-rata selisih antara rendemen perkiraan dan rendemen sebenarnya, dalam poin persen. Makin kecil makin baik. Pembandingnya adalah baseline, yaitu tebakan yang selalu memakai rata-rata rendemen data latih.

Alurnya: model dilatih di data latih, dipilih berdasarkan data validasi, lalu hasil akhir dilaporkan di data uji.

| Model                                | Fitur                   | MAE validasi | MAE uji | Lebih baik dari baseline (uji) |
| ------------------------------------ | ----------------------- | ------------ | ------- | ------------------------------ |
| Baseline (rata-rata)                 | tidak ada               | 1,705        | 1,688   | 0%                             |
| `ridge_harga`                        | harga                   | 1,372        | 1,375   | 18,5%                          |
| `ridge_pengepul`                     | pengepul                | 1,643        | 1,553   | 8,0%                           |
| **`ridge_pengepul_harga`** (dipilih) | pengepul dan harga      | 1,375        | 1,301   | 22,9%                          |
| `ridge_semua`                        | ditambah oven dan berat | 1,371        | 1,303   | 22,8%                          |
| Random Forest                        | ditambah oven dan berat | 1,404        | 1,349   | 20,1%                          |
| Gradient Boosting                    | ditambah oven dan berat | 1,396        | 1,289   | 23,6%                          |

Model Ridge adalah regresi linear. Dalam rupiah, biaya per kg yang diperkirakan model terpilih meleset rata-rata sekitar Rp212 per nota di data uji. Baseline meleset sekitar Rp275.

**Cara memilih model.** Dipilih model dengan MAE validasi terkecil. Kalau selisihnya kurang dari 0,1 poin, dipilih yang paling sederhana. Ada satu syarat tambahan: model harus memakai data pengepul, karena sistem ini membandingkan pengepul.

- Syarat itu ditambahkan setelah hasil perbandingan terlihat. Tanpa syarat itu, yang terpilih adalah `ridge_harga`. Model itu memberi perkiraan yang sama untuk semua pengepul pada harga yang sama, jadi tidak bisa dipakai untuk membuat peringkat.
- Model `ridge_harga` dan `ridge_pengepul_harga` dibuat setelah perbandingan awal. Seluruh bagian ini bersifat eksploratif.

**Kenapa `ridge_pengepul_harga`:**

- Model yang lebih rumit hanya unggul kurang dari 0,1 poin. Selisih sekecil itu tidak berarti, jadi dipilih yang paling sederhana.
- Random Forest dan Gradient Boosting tidak lebih baik dari model linear. Itu wajar, karena data dibuat dengan rumus linear.
- Perbaikan sekitar 23% sudah hampir mentok. Gangguan acak di data memang tidak bisa diperkirakan oleh model apa pun.
- Model final dilatih ulang memakai data latih dan data validasi.

**Seberapa pasti hasilnya:**

- Untuk satu nota, rendemen bisa meleset sekitar 3,4 poin persen ke atas atau ke bawah (rentang 95%).
- Untuk peringkat pengepul, rentang biaya dihitung dari rata-rata semua nota pengepul itu, jadi jauh lebih sempit.
- Rentang peringkat itu tidak memperhitungkan ketidakpastian pengaruh harga. Ia juga tidak memperhitungkan bahwa ciri tiap pengepul hanyalah hasil satu kali undian seed.

**Hasil lengkap di data uji.** Selain MAE, tabel di bawah memuat RMSE (selisih yang lebih menghukum kesalahan besar) dan rata-rata selisih biaya per kg per nota.

| Model                                | MAE (poin) | RMSE (poin) | Selisih biaya per kg (Rp) |
| ------------------------------------ | ---------- | ----------- | ------------------------- |
| Baseline (rata-rata)                 | 1,688      | 2,100       | 275                       |
| `ridge_harga`                        | 1,375      | 1,702       | 224                       |
| `ridge_pengepul`                     | 1,553      | 1,896       | 253                       |
| **`ridge_pengepul_harga`** (dipilih) | 1,301      | 1,601       | 212                       |
| `ridge_semua`                        | 1,303      | 1,606       | 213                       |
| Random Forest                        | 1,349      | 1,660       | 220                       |
| Gradient Boosting                    | 1,289      | 1,595       | 210                       |

**Penyetelan hyperparameter.** Parameter alpha pada Ridge dicoba dari 0,01 sampai 1000 dan dipilih di data validasi.

| alpha       | MAE validasi | MAE uji |
| ----------- | ------------ | ------- |
| 0,01        | 1,376        | 1,302   |
| 0,1         | 1,376        | 1,302   |
| 1 (dipakai) | 1,375        | 1,301   |
| 10          | 1,371        | 1,302   |
| 100         | 1,357        | 1,316   |
| 1000        | 1,414        | 1,423   |

Alpha 100 terbaik di validasi, tetapi selisihnya hanya 0,018 poin (di bawah batas 0,1) dan hasilnya lebih buruk di data uji. Karena itu alpha tetap 1. Penyetelan tidak memperbaiki model. Wajar, karena modelnya hanya punya dua fitur dan hasilnya sudah dekat dengan batas yang bisa dicapai (lihat atas). Augmentasi data tidak dipakai: data sintetis sudah bisa dibuat sebanyak apa pun, dan augmentasi tidak menambah informasi yang bukan dari aturan pembuatnya.

**Validasi terhadap kunci jawaban data sintetis.** Karena data dibuat dari aturan yang diketahui, kita bisa mengecek apakah model menemukan aturan itu (`python -m src.validasi`).

- Pengaruh harga yang ditemukan model: 6,95e-5 per rupiah. Yang ditanam: 7e-5.
- Peringkat pengepul menurut biaya per kg: korelasi Spearman 0,93, Kendall tau 0,86. Pengepul termurah cocok, dan 2 dari 3 pengepul teratas cocok.
- Pengepul yang tertukar urutannya adalah yang biayanya memang nyaris sama, dan di aplikasi ditandai "hampir sama".
- Rentang 95% untuk satu nota memuat 98% nilai sebenarnya di data uji, jadi sedikit lebih lebar dari seharusnya, bukan lebih sempit.

Kunci jawaban ini berasal dari pembuat data. Hasil ini membuktikan model menemukan aturan data, bukan bahwa model akan akurat di usaha nyata.

**Keseimbangan data.** Tugas ini regresi, jadi tidak ada kelas yang perlu diseimbangkan. Jumlah nota per pengepul sudah cukup merata (231 sampai 293).

**Belum dihitung:** biaya per kg baru berisi harga gabah ÷ rendemen. Ongkos giling, pelet, dan pengangkutan belum termasuk.

## 5. Layanan API

Dibuat dengan FastAPI. Halaman dokumentasi yang bisa dicoba ada di `/docs`. Setiap respons memuat `data_basis: "sintetis"`, dan tampilan aplikasi wajib menampilkan tulisan DATA SIMULASI.

| Endpoint                    | Fungsi                                                                                                             |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `GET /health`               | status layanan dan versi model                                                                                     |
| `GET /v1/pengepul`          | daftar pengepul, harga biasanya, dan jumlah nota (untuk mengisi form Mode 2)                                       |
| `POST /v1/predict-rendemen` | kirim `{pengepul, harga_beli_kg}`, dapat perkiraan rendemen satu nota dan rentang 95%                              |
| `POST /v1/rank-pengepul`    | kirim `{penawaran?, urut?, top_k?}`, dapat peringkat, biaya per kg, rentang biaya, `selisih_bermakna`, dan catatan |
| `POST /v1/explain`          | kirim `{hasil}`, dapat penjelasan bahasa sehari-hari. Kolom `sumber` berisi `llm` atau `template`                  |

Isian `penawaran` boleh dikosongkan. Formatnya `[{pengepul, harga_beli_kg}]`. Pengepul yang tidak disebut memakai harga biasanya. Isian `urut` bernilai `biaya` (bawaan) atau `rendemen`.

**Kode status:**

- 200: berhasil.
- 422: isian salah, misalnya nama pengepul tidak ada, harga di luar 3.000 sampai 15.000, pengepul diisi dua kali, atau kolom wajib kosong.
- 503: model belum siap.
- `/v1/explain` selalu 200. Kalau fitur Gen AI gagal, ia memakai penjelasan template.

Kalau harga yang diisi jauh di luar harga di data latih, respons tetap 200 tetapi ada catatan bahwa perkiraannya kurang bisa dipercaya.

## 6. Fitur Gen AI

Endpoint `/v1/explain` menjelaskan hasil peringkat dalam bahasa Indonesia sederhana untuk pemilik usaha. Layanannya memakai API Gemini dari Google, model `gemini-3.5-flash-lite`. Model dan kunci diatur lewat file `.env` (lihat bagian 7).

Cara kerjanya:

1. Kode mengubah hasil peringkat menjadi lembar fakta. Semua angka ditulis oleh kode, bukan oleh LLM.
2. LLM hanya diminta menjelaskan ulang isi lembar fakta itu.
3. Jawaban LLM diperiksa sebelum dipakai. Jawaban ditolak kalau memuat angka yang tidak ada di fakta, tidak menyebut bahwa datanya simulasi, tidak menyebut bahwa selisih belum bermakna (saat memang begitu), memuat klaim sebab-akibat atau janji, atau menunjuk satu pengepul sebagai yang terbaik.
4. Kalau kunci kosong, API gagal atau lambat, kuota habis, atau jawaban ditolak, sistem memakai penjelasan template. Fitur ini tidak pernah mengembalikan error.

Ada 25 uji otomatis di `genai/test_explain.py`. Uji itu tidak memanggil API sungguhan, jadi tidak memakai kuota. Untuk mencoba dengan API asli, jalankan `python -m genai.cek_live`.

## 7. Sumber dan pustaka

**Data.**

- Data sintetis `dataset_sintetis_rendemen.csv`: dibuat tim Data Science (notebook `Data_Sintetis_UD_Untung_Lestari.ipynb`, seed 20261207).
- Kalibrasi parameter data sintetis: statistik ringkas dari catatan penggilingan UD Untung Lestari (rata-rata dan sebaran harga beli, berat, rendemen, pengaruh harga, proporsi oven). Data asli tidak disertakan di repository dan tidak dipakai untuk melatih model.
- `dasar_sintetis.csv`: parameter yang ditanam pembuat data, hanya dipakai untuk validasi.

**Pustaka Python** (semuanya sumber terbuka):

| Pustaka       | Dipakai untuk                                                 | Tautan                                     |
| ------------- | ------------------------------------------------------------- | ------------------------------------------ |
| scikit-learn  | pipeline, model Ridge/Random Forest/Gradient Boosting, metrik | https://scikit-learn.org                   |
| pandas        | pengolahan data                                               | https://pandas.pydata.org                  |
| NumPy         | perhitungan numerik                                           | https://numpy.org                          |
| SciPy         | korelasi peringkat pada validasi                              | https://scipy.org                          |
| joblib        | menyimpan model                                               | https://joblib.readthedocs.io              |
| FastAPI       | REST API                                                      | https://fastapi.tiangolo.com               |
| Uvicorn       | server untuk FastAPI                                          | https://www.uvicorn.org                    |
| Pydantic      | validasi isian API                                            | https://docs.pydantic.dev                  |
| python-dotenv | membaca file `.env`                                           | https://github.com/theskumar/python-dotenv |
| google-genai  | memanggil API Gemini                                          | https://github.com/googleapis/python-genai |
| pytest        | uji otomatis                                                  | https://pytest.org                         |

**Layanan.** Google Gemini API (model `gemini-3.5-flash-lite`) untuk fitur penjelasan: https://ai.google.dev

Versi pustaka yang dipakai tercantum di `requirements.txt`.

## 8. Cara menjalankan

Ambil kode dan siapkan lingkungan Python:

```bash
git clone https://github.com/Batozae/model-ai-untung-lestari.git
cd <folder-repo>
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell. Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Buat file `.env` di folder utama. File ini jangan di-commit.

```
GENAI_API_KEY=isi_kunci_anda
GENAI_MODEL=gemini-3.5-flash-lite
```

Latih model, lalu jalankan layanan. Semua perintah dijalankan dari folder utama repo.

```bash
python -m src.train_final           # membuat models/rendemen_model.joblib dan models/meta.json
uvicorn api.main:app --reload       # buka http://127.0.0.1:8000/docs
python -m pytest genai/test_explain.py -q
```

Isi folder:

- `src/`: data, pipeline, evaluasi, dan pelatihan model
- `api/`: layanan FastAPI
- `genai/`: penjelasan hasil dengan Gen AI
- `models/`: hasil pelatihan (file `.joblib` tidak di-commit)
- `data/processed/`: data sintetis

## 9. Alamat layanan online

Layanan model AI berjalan di Azure Container Apps (region Indonesia Central).

- Alamat dasar: https://untung-lestari-ai.livelysea-2207ed92.indonesiacentral.azurecontainerapps.io
- Dokumentasi Swagger: alamat dasar + `/docs`
- Cek status: alamat dasar + `/health`

| Endpoint                    | Fungsi                                                               |
| --------------------------- | -------------------------------------------------------------------- |
| `GET /health`               | Status layanan dan versi model                                       |
| `GET /v1/pengepul`          | Daftar pengepul dan harga tipikal                                    |
| `POST /v1/predict-rendemen` | Prediksi rendemen                                                    |
| `POST /v1/rank-pengepul`    | Peringkat pengepul (Mode 1 tanpa penawaran, Mode 2 dengan penawaran) |
| `POST /v1/explain`          | Penjelasan hasil dengan Gen AI                                       |

Catatan penggunaan:

- Layanan berhenti otomatis saat tidak dipakai untuk menghemat biaya. Permintaan pertama setelah itu bisa memakan waktu hingga sekitar satu menit; permintaan berikutnya cepat.
- Semua angka berasal dari data simulasi (sintetis), bukan data nyata UD Untung Lestari.
- `/v1/explain` mengembalikan `sumber: "llm"` bila jawaban Gen AI lolos pemeriksaan, atau `sumber: "template"` bila jatuh ke teks cadangan.
