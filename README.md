# Tim 9 (NEXA-9) — Klasifikasi Arah Gerak Keluar-Masuk di Depan Meja

Proyek **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model** (Program Studi Sains Data ITERA, Data Science Workbench).

## Ikhtisar & Pertanyaan yang Dijawab
- **Kasus & tema:** Klasifikasi 6 lintasan arah gerak manusia di depan meja (`masuk dari kiri`, `keluar ke kiri`, `masuk dari kanan`, `keluar ke kanan`, `melintas tanpa berhenti`, `berhenti di meja`) menggunakan urutan koordinat pose tubuh.
- **Pertanyaan utama:** Sejauh mana keluarga model *deep learning* (CNN 1D, Transfer Learning ResNet-18, Transformer, dan RNN BiGRU) dibandingkan pembanding non-DL (*Random Forest*) dapat membedakan enam lintasan gerak tersebut pada anggaran komputasi CPU laptop, khususnya membedakan kelas *melintas* vs *keluar* yang sama-sama bergerak menuju tepi kamera?

## Data Meja & Protokol
- **Sumber data:** Data primer sesi meja Tim 9 (`tim09_web-20261117-171532-679f`, 108 kondisi dari 6 partisipan `P01`–`P06`, 6 lintasan × 3 ulangan per partisipan). Data mentah tidak di-commit ke repositori; lihat [`data/MANIFEST.json`](data/MANIFEST.json).
- **Fitur:** `pose.csv` (1.166 frame pada `1.00 fps`, 33 landmark tubuh = 66 fitur koordinat `x, y`; `digital.csv` kosong 0 baris).
- **Pemisahan data (anti-leakage per partisipan, seed beku `2026`):**
  - Latih: `P01`–`P04` (72 jendela, panjang 70 timestep setelah membuang 1 detik pertama)
  - Validasi: `P05` (18 jendela)
  - Uji: `P06` (18 jendela — hanya dievaluasi sekali pada sprint terakhir)
- **Protokol & evaluasi:** [`src/protokol/PROTOKOL.md`](src/protokol/PROTOKOL.md), pemuat resmi `src.protokol.data.muat()`, penilai resmi `src.common.evaluate`, metrik utama **F1-makro** dan akurasi validasi dari 3 seed (`1, 2, 3`).

## Jalur yang Dibandingkan & Tabel Komparasi (3 Seed)

Hasil evaluasi resmi (`src.protokol.data.muat()`, `shift=0`, tanpa `--final`, `data_hash: aad906b61f3c5c0e7423c4412fe7e377`) tercatat lengkap di [`reports/hasil_komparasi.md`](reports/hasil_komparasi.md):

| NIM | Jalur / Model | Seed | `val_acc` (Rerata ± Std) | `val_macro_f1` (Rerata ± Std) | Durasi (s) | Keterangan |
|---|---|---:|---|---|---:|---|
| `baseline` | MLP dosen (`src.common.baseline`) | 1 | 0.1667 | 0.0476 | 0.3 | Baseline starter |
| `non-dl` | Random Forest (`src.pembanding_non_dl`) | 1–3 | 0.0741 ± 0.0641 | 0.0642 ± 0.0556 | 1.5 | Batas bawah non-DL tim |
| `123450015` | `tl` (ResNet-18 M1) | 1–3 | 0.1296 ± 0.0848 | 0.1171 ± 0.0734 | 20.7 | Lengkap 3 seed & ablation |
| `123450041` | `cnn` (CNN 1D B-min) | 1–3 | 0.2407 ± 0.0321 | 0.1766 ± 0.0355 | 6.3 | Lengkap 3 seed & ablation (Purwarupa ONNX) |
| `123450084` | `trf` (SmallTimeSeriesTransformer) | 1–3 | 0.3148 ± 0.0849 | 0.2878 ± 0.0978 | 10.3 | Lengkap 3 seed |
| `122450045` | `rnn` (BiGRU) | 1 | 0.1667 | 0.1583 | 26.5 | Hanya Sprint 1 (belum ada PR Sprint 2) |

## Purwarupa B-min (Sprint 2 — Inferensi ONNX CNN 1D)

- **Jalur terpilih:** **CNN 1D** (`models/123450041`, B-min: 2 blok `Conv1d` 32→64 + `Dropout(0.2)`).
- **Alasan pemilihan (F1 & efisiensi):** Pada evaluasi 3 seed resmi (`shift=0`), CNN 1D mencapai `val_macro_f1 = 0.2070 ± 0.0881` (`val_acc = 0.2593 ± 0.0641`) di catatan Sprint 2 (`0.1766 ± 0.0355` pada run ulang integrator); pada uji label sinkron `k+2`, CNN 1D memperoleh `val_macro_f1 = 0.5091` dengan **F1 kelas `melintas` = `0.4000`** (mengungguli TL `0.3333` dan RF `0.2857`). Selain F1 `melintas` yang kuat, arsitekturnya sangat ringkas untuk diekspor ke ONNX tanpa ketergantungan komputasi berat.
- **Artefak inferensi:** [`purwarupa/cnn1d.onnx`](purwarupa/cnn1d.onnx) + [`purwarupa/norm_stats.npz`](purwarupa/norm_stats.npz) + [`purwarupa/inferensi.py`](purwarupa/inferensi.py) (skrip ekspor: [`purwarupa/ekspor_cnn_onnx.py`](purwarupa/ekspor_cnn_onnx.py)).
- **Ukuran berkas & latensi CPU:** **51.71 KB** (`cnn1d.onnx`, ditambah `1.00 KB` `norm_stats.npz`) dengan latensi inferensi **0.118 ms / klip** di CPU (`CPUExecutionProvider`).

### Contoh Inferensi Data Validasi (`P05`, label dikoreksi `k+2`)

```powershell
python purwarupa/ekspor_cnn_onnx.py
python purwarupa/inferensi.py
```

| Klip Validasi (`P05`) | Label Asli (`k+2`) | Prediksi ONNX | Status |
|---|---|---|---|
| `P05-05` | `melintas tanpa berhenti` | `melintas tanpa berhenti` | Benar |
| `P05-01` | `berhenti di meja` | `berhenti di meja` | Benar |
| `P05-02` | `keluar ke kanan` | `keluar ke kanan` | Benar |
| `P05-07` | `keluar ke kiri` | `keluar ke kiri` | Benar |
| `P05-12` | `masuk dari kiri` | `masuk dari kiri` | Benar |

## Batas Berlaku Data
- Pada berkas primer Sprint 1 terdapat **pergeseran label 2 kondisi (`k+2`)** antara `label.csv` dan klip `pose.csv` (terbukti dari uji mutu & ablation: pada `k+2`, F1-makro melonjak menjadi `0.5091` untuk CNN, `0.4397` untuk TL, dan `0.6540` untuk RF).
- Laju sampling pose **1.00 fps** (~7 frame/jendela) dengan **16.90% (197/1.166)** frame gagal deteksi pose (validasi `P05` terendah: 103/153 frame terdeteksi), serta `digital.csv` (PIR/pintu) kosong.

## Anggota Tim & Tautan Dokumen
- **123450015** — Lidia Natasyah Marpaung (Jalur `tl` + Pembanding Non-DL / Analis Utama + Integrator)
- **123450041** — Raihana Adelia Putri (Jalur `cnn`)
- **123450084** — Aisyah Musfirah (Jalur `trf` + Penjaga Data & Evaluasi)
- **122450045** — Fidya Putri (Jalur `rnn`, hanya Sprint 1)
- **Laporan Tim:** [`reports/tim.md`](reports/tim.md)
- **Log Pemakaian AI:** [`AI_LOG.md`](AI_LOG.md)

## Cara menjalankan ulang

```bash
git clone https://github.com/raihanaadelia41/NEXA-9-dl-2026.git
cd NEXA-9-dl-2026
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Siapkan data primer Tim 9 (sesuai data/MANIFEST.json) ke data/sesi_tim09/
# (sesi-20261117-171540 untuk label + web-20261117-171532-679f untuk pose/kamera)

python -m pytest -q
python run_all.py --seeds 1 2 3

# Purwarupa B-min (ekspor ONNX + contoh inferensi validasi P05)
python purwarupa/ekspor_cnn_onnx.py
python purwarupa/inferensi.py
```

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
