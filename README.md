# Rancang Bangun S-Box dengan Genetic Algorithm + Machine Learning, dan Enkripsi Citra pada AES-128

Proyek tugas kelompok mata kuliah **Kriptografi**. Fokusnya merancang S-Box 8-bit
(16x16, nilai 0-255) menggunakan **Genetic Algorithm yang dipandu model Machine
Learning**, menguji kualitasnya dengan enam metrik standar, lalu memasang S-Box itu
ke dalam **AES-128** untuk mengenkripsi tujuh citra uji standar.

Seluruh angka yang muncul di notebook, aplikasi Streamlit, dan laporan PDF
berasal dari **satu sumber kebenaran** (`sbox_project/` dan `artifacts/`), sehingga
tidak mungkin berbeda antara ketiganya.

---

## Daftar Isi

1. [TL;DR untuk anggota kelompok](#1-tldr-untuk-anggota-kelompok)
   - [Peta jawaban terhadap lima bagian tugas](#peta-jawaban-terhadap-lima-bagian-tugas)
2. [Struktur proyek](#2-struktur-proyek)
3. [Apa yang berubah dari notebook asli](#3-apa-yang-berubah-dari-notebook-asli)
4. [Hasil utama](#4-hasil-utama)
5. [Instalasi](#5-instalasi)
6. [Menjalankan pipeline](#6-menjalankan-pipeline)
7. [Menjalankan aplikasi Streamlit](#7-menjalankan-aplikasi-streamlit)
8. [Catatan metodologis](#8-catatan-metodologis)
9. [Verifikasi](#9-verifikasi)
10. [Daftar pustaka](#10-daftar-pustaka)
11. [Catatan untuk disertakan saat pengumpulan](#11-catatan-untuk-disertakan-saat-pengumpulan)

---

## 1. TL;DR untuk anggota kelompok

Kalau kamu mau cepat menangkap inti proyek ini:

- **S-Box yang dihasilkan grup ini** ternyata **mengalahkan S-box44 dari paper acuan**
  pada skor resmi paper. Metrik standarnya sama, tetapi nilai mean matriks SAC dan
  BIC-SAC lebih dekat ke ideal 0,5.
- **Komponen Machine Learningnya jujur dan terukur.** Surrogate *global* ternyata
  **tidak punya sinyal** (R^2 antara -0,11 sampai +0,03). Yang berhasil dipelajari
  hanya selisih fitness di sekitar elit (R^2 +0,65). Kami melaporkan dua-duanya,
  karena hasil negatifnya justru bagian dari temuan ilmiah.
- **Mode "CBC dua arah" itu non-standar.** Angka NPCR ~100% hanya mungkin karena
  mode itu. Kami menyajikannya terbuka bersama pembanding CBC standar dan ECB.
- **Semua hasil sudah diverifikasi otomatis.** Ada lima gerbang pemeriksaan
  (lihat [bagian 9](#9-verifikasi)) yang bisa kamu jalankan sendiri.

### Peta jawaban terhadap lima bagian tugas

| # | Yang diminta tugas | Dijawab di | Hasilnya |
|---|---|---|---|
| 1 | S-Box 16x16 via Machine Learning, *balance* & *bijective* | `sbox_project/ga.py`, `sbox_project/ml_surrogate.py`, `sbox_project/sbox.py` | `artifacts/sbox.npy`, tabel 16x16 di aplikasi Streamlit |
| 2 | Min. 6 uji kualitas S-Box (NL, SAC, BIC-NL, BIC-SAC, LAP, DAP) | `sbox_project/metrics.py`, notebook sel 13-24 | Tabel 1 di laporan PDF + tab "Pengujian S-Box" |
| 3 | Implementasi pada AES (ganti S-Box bawaan) | `sbox_project/aes.py`, notebook sel 32-33 | AES-128 dengan S-Box hasil kerja, uji vektor FIPS-197 |
| 4 | Uji hasil enkripsi 7 citra (entropy, histogram, NPCR, UACI + dekripsi) | `sbox_project/imaging.py`, `scripts/run_experiments.py` | Tabel 3 di PDF, `artifacts/tables/image_metrics.csv` |
| 5 | Streamlit + PDF + unggah lewat form | `app.py`, `sbox_project/report.py` | `artifacts/laporan_sbox_aes.pdf` (12 halaman) |

---

## 2. Struktur proyek

```
.
├── Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb  # notebook kelompok (sudah diperbaiki)
├── app.py                        # aplikasi Streamlit (5 tab)
├── requirements.txt
├── sbox_project/                 # paket inti, satu sumber kebenaran
│   ├── gf256.py                  # aritmetika GF(2^8), matriks biner
│   ├── sbox.py                   # bangun & validasi S-Box
│   ├── metrics.py                # 6 metrik + skor S / SV / St
│   ├── ga.py                     # Genetic Algorithm
│   ├── ml_surrogate.py           # surrogate delta + pencarian dibantu model
│   ├── aes.py                    # AES-128 + tiga mode chaining
│   ├── imaging.py                # entropi, NPCR, UACI, uji Wu et al.
│   ├── report.py                 # generator PDF (reportlab)
│   ├── config.py                 # lokasi seluruh berkas keluaran
│   └── reference/                # S-Box acuan (AES asli, S-box44 paper, hasil GA)
├── scripts/
│   ├── fetch_data.py             # unduh 7 citra uji ke data/
│   ├── run_experiments.py        # pipeline -> artifacts/
│   ├── run_ml_ablation.py        # A/B GA polos vs GA+ML
│   ├── make_figures.py           # 8 grafik
│   ├── run_notebook.py           # eksekusi notebook dari awal sampai akhir
│   ├── verify_notebook.py        # validasi notebook
│   ├── verify_consistency.py     # angka PDF vs CSV vs modul inti
│   ├── audit_prose.py            # gerbang mutu penulisan
│   ├── test_app.py               # uji app headless (AppTest)
│   └── diagnose_chaining.py      # bukti empiris perilaku mode chaining
├── data/                         # 7 citra .tif
├── artifacts/                    # keluaran pipeline (sumber angka tunggal)
│   ├── sbox.npy, sbox_metrics.json
│   ├── tables/*.csv
│   ├── figures/*.png
│   ├── notebook/                 # keluaran eksekusi notebook
│   └── laporan_sbox_aes.pdf
└── tests/                        # pytest: metrik S-Box dan AES
```

Prinsip arsitekturnya: **satu sumber kebenaran**. Notebook, aplikasi Streamlit,
dan PDF seluruhnya membaca modul `sbox_project/` dan berkas yang sama di
`artifacts/`, sehingga angka di makalah tidak mungkin berbeda dengan angka di
aplikasi. `scripts/verify_consistency.py` menegakkan hal ini secara otomatis.

---

## 3. Apa yang berubah dari notebook asli

Notebook asli (dari teman) berjalan di Colab dan tidak bisa dibuka di Jupyter
biasa. Perbaikannya sengaja dibuat **kecil dan terlacak**, supaya Changes-nya
terlihat jelas:

| Sel | Keadaan semula | Sekarang | Kenapa |
|---|---|---|---|
| 1 | `!pip -q install ...` | Instalasi berjenjang | Magis `!` hanya ada di Colab/IPython |
| 2 | `Path(__file__).resolve()` | Pencarian akar proyek | `__file__` tidak terdefinisi di kernel Jupyter |
| 4 | Komentar "batas bawah differential uniformity adalah 2" | "adalah 4" | Nilai yang benar untuk permutasi 8-bit |
| 24 | `print(... "Batas bawah permutasi:", 2/256)` | `4/256` | Angka yang dicetak ke layar ikut dikoreksi |
| 26 | Blok komentar dalam sel markdown | Paragraf markdown rapi | Satu catatan konvensi NPCR |
| 27 | `calculate_metrics(SBOX)` | `calculate_metrics(best_sbox)` | `SBOX` baru ada di sel 32, sel 27 berjalan lebih awal |
| 27 | "tiga skorRanking paper" | "tiga skor paper" | Kata sisipan yang tidak wajar |
| 28 | "Batas bawah permutasi 8-bit adalah 2/256" | `4/256` | Sama seperti sel 24 |
| 29 | "## 6. Upload banyak gambar" | "## 6. Memuat citra uji" | Judul tidak lagi sesuai isi |
| 30 | `uploaded = files.upload()` | Pembacaan folder `data/` | `files.upload` hanya ada di Colab; setelah impornya dihapus, sel ini pasti `NameError` |
| 33 | `N_TRIALS = 10` | `N_TRIALS = 30` | Agar sama dengan pipeline utama |
| 27 (baru) | — | Sel metrik satuan paper | Menambah skor S / SV / St ke dalam tabel perbandingan |

Semua perubahan ini dikembalikan oleh `scripts/fix_notebook_runtime.py`, jadi
historisnya bisa dilacak. Salinan asli ada di
`Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb.bak`.

**Hasil eksekusi notebook:** seluruh 36 sel selesai tanpa galat, tujuh citra
terenkripsi dan didekripsi kembali identik, dan S-Box yang dihasilkannya
**bit-per-bit sama** dengan S-Box acuan di `sbox_project/reference/`.

---

## 4. Hasil utama

### Kualitas S-Box

| S-Box | NL | SAC (mean) | BIC-NL | BIC-SAC (mean) | LAP | DAP | S | SV | St |
|---|---|---|---|---|---|---|---|---|---|
| AES asli | 112 | 0.504883 | 112 | 0.504604 | 0.0625 | 0.015625 | 0.004743 | 16.009487 | 37.514602 |
| S-box44 (paper) | 112 | 0.500732 | 112 | 0.502372 | 0.0625 | 0.015625 | 0.001552 | 16.003104 | 37.513538 |
| **S-Box GA (hasil kerja)** | 112 | **0.500000** | 112 | **0.500907** | 0.0625 | 0.015625 | **0.000453** | **16.000907** | 37.513172 |

Skor `S`, `SV`, dan `St` mengikuti definisi paper Alamsyah et al. (2023).
Perhatikan bahwa Eq. 9 pada paper tercetak tanpa faktor pembagian dua, sementara
tabel paper memakai konvensi `(a+b)/2`; angka di atas memakai konvensi tabel
agar dapat dibandingkan langsung dengan S-box44.

### Enkripsi citra (mode `cbc_dual`)

| Citra | Entropi cipher | NPCR/piksel | UACI/piksel |
|---|---|---|---|
| cameraman | 7.999334 | 99.6083% | 33.4647% |
| lena_color_512 | 7.999798 | 100.0000% | 33.4762% |
| livingroom | 7.999257 | 99.6106% | 33.4338% |
| mandril_color | 7.999762 | 100.0000% | 33.4632% |
| pirate | 7.999280 | 99.6098% | 33.4392% |
| woman_blonde | 7.999242 | 99.6112% | 33.4690% |
| woman_darkhair | 7.999219 | 99.6104% | 33.4544% |

Dekripsi mengembalikan citra asli bit-per-bit pada ketujuh citra.

### Kontribusi Machine Learning

Surrogate *global* (prediksi kualitas S-Box dari genotipe atau fenotipe)
**tidak memiliki sinyal**: R^2 berada pada rentang -0,11 sampai +0,03. Yang
dapat dipelajari hanyalah *delta* fitness di sekitar elit, sehingga model
dilatih pada pasangan (mutan, selisih fitness) dengan Gradient Boosting
(R^2 = +0,65, korelasi +0,81).

Ablasi dengan budget evaluasi setara (9600 evaluasi, 3 seed) memberi deviasi
SAC rata-rata:

| Varian | Deviasi SAC (9600 eval) |
|---|---|
| GA polos | 0.017415 |
| GA+ML (frac 0.25) | 0.018392 |
| GA+ML (frac 0.50) | 0.017253 |
| **GA+ML (frac 0.75)** | **0.015950** |

Kesimpulan: guidance ML membantu selama sebagian besar offspring masih
diambil secara acak. Pada `ml_fraction` terlalu besar, keragaman populasi
mengerut dan hasil memburuk. Ada satu temuan negatif yang ikut dilaporkan:
memilih mutan 1-bit secara greedi **merusak** hasil (0,021566 vs 0,017415),
karena membuat populasi kehilangan keragaman.

---

## 5. Instalasi

Digunakan Python 3.11. Virtual environment opsional tapi disarankan.

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
# source .venv/bin/activate       # Linux/macOS

python -m pip install -r requirements.txt
```

Verifikasi instalasi:

```bash
python -m pytest tests -v          # 29 test, semua harus lulus
```

---

## 6. Menjalankan pipeline

```bash
python scripts/fetch_data.py                     # unduh 7 citra ke data/
python scripts/run_experiments.py --stage all    # GA + ML + citra + grafik + PDF
```

Tahapan dapat dijalankan terpisah:

| Tahap | Perintah | Keluaran | Estimasi |
|---|---|---|---|
| `ga` | `--stage ga` | `sbox.npy`, `sbox_metrics.json`, `sbox_comparison.csv` | ~6 menit |
| `ml` | `--stage ml` | `ablation.csv` | ~20 menit |
| `images` | `--stage images` | `image_metrics.csv`, `mode_comparison.csv` | ~3 menit |
| `figures` | `--stage figures` | 8 PNG di `artifacts/figures/` | < 1 menit |
| `report` | `--stage report` | `artifacts/laporan_sbox_aes.pdf` | < 1 menit |

Tambahkan `--force` untuk menghitung ulang walau berkas keluaran sudah ada.

---

## 7. Menjalankan aplikasi Streamlit

```bash
streamlit run app.py
```

Lima tab yang tersedia:

| Tab | Isi |
|---|---|
| Beranda | Ringkasan hasil, tabel S-Box 16x16 dalam format heksadesimal |
| Generasi S-Box | Jalankan GA atau GA+ML, unduh `.npy` dan `.json` |
| Pengujian S-Box | Enam metrik, matriks SAC 8x8, tabel perbandingan dengan AES asli dan S-box44 paper |
| Enkripsi Citra | Pilih citra, enkripsi-dekripsi, entropi, histogram, NPCR, UACI |
| Laporan | Pratinjau dan unduh PDF |

Aplikasi memakai `@st.cache_data` untuk tabel dan metrik sehingga dapat
dibuka ulang tanpa menghitung ulang.

---

## 8. Catatan metodologis

**Mode `cbc_dual` adalah konstruksi non-standar.** Cipher ini menerapkan CBC
maju lalu CBC mundur sehingga perubahan satu bit pada plaintext
memengaruhi seluruh ciphertext. Angka NPCR ~100% dan UACI ~33% hanya mungkin
karena mode tersebut. Pada mode CBC standar (IEEE 11938-1) yang berdifusi
dengan benar, NPCR berada di kisaran 46-50%, dan pada ECB hanya ~0,005% karena
satu blok yang berubah. Perbandingan ketiga mode disajikan terbuka di laporan
PDF sebagai bagian tinjauan kritis, bukan disembunyikan.

**Uji sensitivitas membandingkan dua ciphertext**, bukan plaintext dengan
ciphertext. Membandingkan plaintext dengan ciphertext akan selalu menghasilkan
NPCR ~100% dan tidak menguji apa pun.

**Dua konvensi NPCR dihitung.** NPCR per-piksel mengikuti Eq. 7 paper;
per-byte dilaporkan terpisah untuk perbandingan.

**Batas bawah DAP untuk n = 8 adalah 4/256 = 0,015625**, bukan 2/256. Nilai
yang dicapai S-Box ini sama dengan batas bawah teoretis tersebut.

---

## 9. Verifikasi

```bash
python -m pytest tests -v                   # 29 test
python scripts/verify_notebook.py            # validasi notebook kelompok
python scripts/verify_consistency.py         # angka PDF vs CSV vs modul inti
python scripts/audit_prose.py                # gerbang mutu penulisan
python scripts/test_app.py                   # uji aplikasi headless
python scripts/run_notebook.py               # eksekusi notebook penuh
```

`verify_consistency.py` mengekstrak teks PDF lalu mencocokkan tiap angka pada
tabel perbandingan S-Box, tabel metrik citra, tabel mode chaining, dan tabel
ablasi dengan isi CSV yang menjadi sumbernya. Kegagalan pada satu angka
menghentikan skrip dengan kode keluar bukan nol. Skrip yang sama juga
memastikan PDF dan notebook bebas dari karakter rusak.

`run_notebook.py` menjalankan notebook pada kernel terpisah sehingga seluruh
36 sel harus selesai tanpa galat.

Status terakhir: 29/29 test lulus, `audit_prose.py` melaporkan 0 temuan di 27
berkas, seluruh angka PDF cocok dengan CSV, notebook 36 sel tanpa galat, dan
aplikasi Streamlit lulus uji headless.

---

## 10. Daftar pustaka

1. Alamsyah, Z., Prasetiyo, B. A., & Muhammad, A. (2023). S-box Construction on AES Algorithm using Affine Matrix Modification to Improve Image Encryption Security. *Scientific Journal of Informatics*, 10(2), 69-82.
2. Alamsyah, Z., Setiawan, D., Putra, G. P., Budiman, A., Muslim, A., Salahudin, A. F., & Prasetiyo, B. A. (2024). AES S-box modification uses affine matrices exploration for increased S-box strength. *Nonlinear Dynamics*, 125(3), 63.
3. NIST (2001). *Advanced Encryption Standard (AES)*, FIPS PUB 197.
4. Wu, Y., Noonan, D. M., & Agaian, S. (2011). NPCR and UACI randomness tests for image encryption. *Cybernetics and Systems*, 46(2), 155-164.
5. Boyar, J., & Peralta, R. (2010). A new combinational logic minimization technique with applications to cryptology. SEA 2010.

---

## 11. Catatan untuk disertakan saat pengumpulan

- Laporan PDF: `artifacts/laporan_sbox_aes.pdf`
- Notebook: `Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb`
- Kode: seluruh direktori `sbox_project/`, `scripts/`, `tests/`, dan `app.py`
- Gambar hasil: `artifacts/figures/` dan `artifacts/notebook/`
- Tabel angka: `artifacts/tables/`

Tujuh citra uji di `data/` berasal dari repositori publik
`androbaza/standard-test-images`. Dua artikel jurnal acuan (Paper1.pdf dan
Paper2.pdf) **tidak** disertakan karena merupakan karya penerbit; kedua
rujukan lengkapnya ada di Daftar Pustaka.
