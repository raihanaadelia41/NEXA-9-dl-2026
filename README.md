# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 : Tabel Komparasi Model Terhadap Data Primer
## Reproduksi Demo Sprint 1

Jalankan perintah berikut dari root repositori:

```powershell
pip install -r requirements.txt
$env:PYTHONIOENCODING="utf-8"   # khusus Windows PowerShell
python run_all.py --seeds 1
```

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

## Purwarupa B-min (Sprint 2 — Inferensi ONNX CNN 1D)

- **Jalur terpilih:** **CNN 1D** (`models/123450041`, B-min: 2 blok `Conv1d` 32→64 + `Dropout(0.2)`).
- **Alasan pemilihan (F1 & efisiensi):** Pada evaluasi 3 seed resmi (`shift=0`), CNN 1D mencapai `val_macro_f1 = 0.2070 ± 0.0881` (`val_acc = 0.2593 ± 0.0641`); pada uji label sinkron `k+2`, CNN 1D memperoleh `val_macro_f1 = 0.5091` dengan **F1 kelas `melintas` = `0.4000`** (mengungguli TL `0.3333` dan RF `0.2857`). Selain akurasi/F1 `melintas` yang baik, arsitekturnya sangat ringkas untuk diekspor ke ONNX tanpa ketergantungan komputasi berat.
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

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
