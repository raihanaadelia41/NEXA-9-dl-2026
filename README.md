# 9 · NEXA — Klasifikasi Arah Gerak Keluar-Masuk di Depan Meja

Proyek **Capstone Deep Learning: Studi komparasi arsitektur deep learning (CNN 1D, Transfer Learning ResNet-18, Transformer, dan RNN BiGRU) serta pembanding non-DL (Random Forest) untuk klasifikasi arah gerak manusia di depan meja berbasis koordinat pose.** 
Program Studi Sains Data ITERA.

## Ikhtisar & Pertanyaan yang Dijawab
- **Kasus & tema:** Klasifikasi 6 lintasan arah gerak manusia di depan meja (`masuk dari kiri`, `keluar ke kiri`, `masuk dari kanan`, `keluar ke kanan`, `melintas tanpa berhenti`, `berhenti di meja`) dari urutan koordinat pose tubuh.
- **Pertanyaan utama:** Sejauh mana keluarga model *deep learning* (**CNN 1D**, **Transfer Learning ResNet-18**, **Transformer**, dan **RNN BiGRU**) dibandingkan pembanding non-DL (**Random Forest**) mampu membedakan 6 lintasan pada anggaran CPU laptop—khususnya memisahkan kelas *melintas* vs *keluar* yang sama-sama bergerak menuju tepi kamera?

## Data Meja & Protokol
- **Sumber data:** Data primer sesi meja Tim 9 (`tim09_web-20261117-171532-679f`, 108 kondisi dari 6 partisipan `P01`–`P06`, 6 lintasan × 3 ulangan). Lihat [`data/MANIFEST.json`](data/MANIFEST.json) dan [`data/CATATAN-SESI.md`](data/CATATAN-SESI.md).
- **Fitur:** `pose.csv` (1.166 frame pada laju aktual `1.00 fps`, 33 landmark tubuh = 66 koordinat `x, y`); berkas sensor `digital.csv` (PIR & pintu) kosong 0 baris.
- **Pemisahan data (anti-leakage per partisipan, seed beku `2026`):**
  - Latih: `P01`–`P04` (72 jendela pada `shift=0`, atau 64 pada `k+2`; panjang `SEQ_LEN = 70` setelah buang 1 detik awal)
  - Validasi: `P05` (18 jendela pada `shift=0`, atau 16 pada `k+2`)
  - Uji: `P06` (18 jendela — **belum disentuh** hingga evaluasi akhir `--final`)
- **Protokol & evaluasi:** [`src/protokol/PROTOKOL.md`](src/protokol/PROTOKOL.md), pemuat resmi `src.protokol.data.muat()`, penilai resmi `src.common.evaluate`, metrik utama **F1-makro** (ditambah akurasi validasi dan F1 kelas `melintas tanpa berhenti`) pada 3 seed (`1, 2, 3`).

## Hasil Komparasi Model

### 1. Evaluasi Resmi 3 Seed (`shift=0`, `data_hash: aad906b61f3c5c0e7423c4412fe7e377`)
Rekap lengkap tersimpan di [`reports/hasil_komparasi.md`](reports/hasil_komparasi.md):

| NIM | Jalur / Model | Parameter | Seed | `val_acc` (Rerata ± Std) | `val_macro_f1` (Rerata ± Std) | Durasi (s) | Status |
|---|---|---:|---:|---|---|---:|---|
| `baseline` | MLP dosen (`src.common.baseline`) | — | 1 | 0.1667 | 0.0476 | 0.3 | Batas bawah starter |
| `non-dl` | Random Forest (`src.pembanding_non_dl`) | — | 1–3 | 0.0741 ± 0.0641 | 0.0642 ± 0.0556 | 1.5 | Pembanding non-DL tim |
| `123450015` | `tl` (ResNet-18 M1, frozen) | 3.078 trainable (11,18M total) | 1–3 | 0.1296 ± 0.0848 | 0.1171 ± 0.0734 | 20.7 | Lengkap 3 seed & ablation |
| `123450041` | `cnn` (CNN 1D B-min) | 12.966 | 1–3 | 0.2407 ± 0.0321 | 0.1766 ± 0.0355 | 6.3 | Lengkap 3 seed & ablation (**Purwarupa ONNX**) |
| `123450084` | `trf` (SmallTimeSeriesTransformer) | 84.550 | 1–3 | 0.3148 ± 0.0849 | 0.2878 ± 0.0978 | 10.3 | Lengkap 3 seed & ablation |
| `122450045` | `rnn` (BiGRU) | 20.362 | 1 | 0.1667 | 0.1583 | 26.5 | Hanya Sprint 1 (belum ada PR Sprint 2) |

### 2. Ringkasan Temuan Ablation Sprint 2 (`k+2` & 6-Fold CV, 1 Seed)
Uji mutu antar-klip menemukan pergeseran label 2 kondisi (`k ↔ k+2`, jendela `17–25,5 s`) di dalam blok yang sama. Ketika label disinkronkan (`k+2`), kinerja seluruh model meningkat jauh di atas tebakan acak (`~0.17`):

| Jalur (NIM) | `val_macro_f1` (`shift=0` → `k+2`) | F1 kelas `melintas` (`k+2`) | 6-Fold CV per Partisipan (`k+2`) |
|---|---:|---:|---:|
| **CNN 1D** (`123450041`) | `0.3087` → **`0.5091`** | **`0.4000`** (naik dari `0.3333` tanpa reg) | **`0.5486 ± 0.1338`** (vs `shift=0`: `0.1580 ± 0.0468`) |
| **TL ResNet-18** (`123450015`) | `0.0972` → **`0.4397`** | `0.3333` (naik dari `0.0000` di M0) | `0.4253 ± 0.0549` (vs `shift=0`: `0.1643 ± 0.0963`) |
| **Transformer** (`123450084`) | `0.2810` vs `0.2365` | `0.2857` (naik dari `0.0000` dengan fitur ujung $\Delta$) | — |
| **Non-DL RF** (`123450015`) | `0.1560` → **`0.6540`** | `0.2857` (fitur lengkap `F0` + `balanced`) | — |

## Purwarupa B-min (Sprint 2 — Inferensi ONNX CNN 1D)
- **Jalur terpilih:** **CNN 1D** (`models/123450041`, B-min: 2 blok `Conv1d` 32→64 + `Dropout(0.2)`, **12.966 parameter**).
- **Alasan pemilihan:** Mengungguli jalur lain pada kelas paling sulit (`melintas`, F1 = **`0.4000`** pada `k+2`), konsisten kuat pada 6-fold CV (**`0.5486 ± 0.1338`**), sangat ringan untuk CPU laptop (`val_macro_f1 = 0.1766 ± 0.0355` pada run resmi `run_all.py`; `0.2070 ± 0.0881` pada run catatan lokal), serta menjaga privasi karena hanya memproses koordinat sendi tanpa citra wajah.
- **Artefak inferensi:** [`purwarupa/cnn1d.onnx`](purwarupa/cnn1d.onnx) (**51.71 KB**) + [`purwarupa/norm_stats.npz`](purwarupa/norm_stats.npz) (**1.00 KB**) + [`purwarupa/inferensi.py`](purwarupa/inferensi.py) (ekspor: [`purwarupa/ekspor_cnn_onnx.py`](purwarupa/ekspor_cnn_onnx.py)).
- **Latensi CPU:** **0.118 ms / klip** (`onnxruntime` `CPUExecutionProvider`).

| Klip Validasi (`P05`, `k+2`) | Label Asli | Prediksi ONNX | Status |
|---|---|---|---|
| `P05-05` | `melintas tanpa berhenti` | `melintas tanpa berhenti` | Benar |
| `P05-01` | `berhenti di meja` | `berhenti di meja` | Benar |
| `P05-02` | `keluar ke kanan` | `keluar ke kanan` | Benar |
| `P05-07` | `keluar ke kiri` | `keluar ke kiri` | Benar |
| `P05-12` | `masuk dari kiri` | `masuk dari kiri` | Benar |

## Batas Berlaku Data
1. **Pergeseran label `k+2`:** Pada berkas sumber `shift=0`, label bergeser 2 kondisi terhadap klip `pose.csv`, sehingga metrik `shift=0` tidak mencerminkan kemampuan pemisahan kelas yang sebenarnya.
2. **Laju kamera & missing pose:** Perekaman berlangsung pada **1.00 fps** (~7 frame/jendela) dengan **16.90% (197/1.166)** frame gagal deteksi pose (validasi `P05` paling rendah: `103/153` frame), dan `digital.csv` (PIR/pintu) kosong.
3. **Ukuran validasi tunggal:** Split tetap `P05` hanya berisi 1 partisipan (18 klip / 16 pada `k+2`), sehingga perbandingan antar-model pada `shift=0` tidak layak di-*overclaim* tanpa validasi silang 6-fold.

## Struktur Repositori & Tautan Dokumen
- [`src/common/`](src/common/) — Evaluator, split beku, `data_hash`, dan baseline starter.
- [`src/protokol/`](src/protokol/) — Pemuat data Tim 9 (`data.py`) dan [`PROTOKOL.md`](src/protokol/PROTOKOL.md).
- [`models/`](models/) — Implementasi & catatan eksperimen tiap anggota (`123450015`, `123450041`, `123450084`, `122450045`).
- [`purwarupa/`](purwarupa/) — Skrip ekspor ONNX dan benchmark inferensi CPU B-min.
- [`reports/tim.md`](reports/tim.md) — Laporan tim 6 bagian lengkap.
- [`reports/hasil_komparasi.md`](reports/hasil_komparasi.md) — Tabel komparasi otomatis `run_all.py`.
- [`AI_LOG.md`](AI_LOG.md) — Catatan pemakaian AI seluruh anggota.

## Anggota Tim
- **123450041** — Raihana Adelia Putri (Jalur `cnn` · Koordinator Partisipan)
- **123450015** — Lidia Natasyah Marpaung (Jalur `tl` · Analis Non-DL, Integrator & Purwarupa ONNX)
- **123450084** — Aisyah Musfirah (Jalur `trf` · Penjaga Data & Evaluasi)
- **122450045** — Eka Fidiya Putri (Jalur `rnn` · Operator Perekam, baru menyelesaikan Sprint 1)

## Cara Menjalankan Ulang
```bash
git clone https://github.com/raihanaadelia41/NEXA-9-dl-2026.git
cd NEXA-9-dl-2026
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Berkas label.csv dan pose.csv Tim 9 sudah tersedia di data/sesi_tim09/
# (lihat data/MANIFEST.json untuk arsip sesi lengkap)

# Opsional: install pytest bila menjalankan uji unit di environment baru
# pip install pytest && python -m pytest -q

python run_all.py --seeds 1 2 3

# Purwarupa B-min (ekspor ONNX + contoh inferensi validasi P05)
python purwarupa/ekspor_cnn_onnx.py
python purwarupa/inferensi.py
```

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
