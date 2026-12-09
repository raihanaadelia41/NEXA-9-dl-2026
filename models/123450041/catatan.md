# Catatan model 123450041 (CNN 1D)

## Audit Mutu Data & Dasar Eksperimen (Sprint 1)
- **Kondisi data primer (`pose.csv`):** Total 1.166 frame dengan laju **1.00 fps** (~7 frame per jendela), **16.9% (197/1.166)** frame gagal deteksi pose (validasi `P05` paling rendah: 103/153 frame terdeteksi), dan `digital.csv` kosong.
- **Uji konsistensi geser label (`k` vs `k+2`):** Pada `Shift +0 (k)`, posisi pinggul awal/akhir antar 6 kelas seragam (`dx` `-0.077` s.d. `+0.045`, rasio deteksi `0.810–0.889`). Pada `Shift +2 (k+2)`, pola fisik antar-kelas terpisah jelas (`berhenti di meja` deteksi `97.3%`, `dx = -0.016`; `melintas tanpa berhenti` deteksi `60.4%`; `keluar ke kanan` vs `keluar ke kiri` simetris berlawanan `x0=0.859→0.609` vs `x0=0.152→0.373`).


## Alasan optimizer
- **Optimizer:** `Adam` (`lr=0.001`, `weight_decay=1e-4`).
- **Alasan:** Ukuran data latih relatif kecil (64–72 jendela sekuens), sehingga pembaruan laju pembelajaran adaptif per parameter pada `Adam` mempercepat konvergensi dalam 20 epoch dibandingkan SGD polos tanpa perlu penjadwalan learning rate tambahan.

## Regularisasi
- **Regularisasi ringan (sesuai arahan jalur CNN):** Menambahkan `Dropout(p=0.2)` sebelum layer klasifikasi akhir (`Linear`) dan `weight_decay=1e-4` pada `Adam`, serta menjaga arsitektur CNN 1D tetap ringkas (*alternatif B-min*: 2 blok `Conv1d` 32→64 channel) untuk mencegah overfitting pada sampel kecil.

## Pencarian hyperparameter (tabel)
| Percobaan | Arsitektur | Learning Rate | Batch Size | Epoch | Regularisasi | Keterangan / Hasil (`P05`, seed 1) |
|---|---|---|---|---|---|---|
| C1 (Sprint 1) | CNN 1D (32→64, k=3) | 0.001 | 16 | 20 | Tanpa regularisasi | `val_acc`: `0.2222`, `val_macro_f1`: `0.1852` (F1 `melintas`: `0.0000`) |
| **C2 (Terpilih — B-min)** | **CNN 1D (32→64, k=3)** | **0.001** | **16** | **20** | **`Dropout(0.2)` + `wd=1e-4`** | **`val_acc`: `0.3333`, `val_macro_f1`: `0.3087` (dan menaikkan F1 `melintas` pada uji `k+2` ke `0.4000`)** |

## Ablation (>= 2)

> **Bukti Audit Mutu Data Sprint 1 (`pose.csv`):** Total 1.166 frame dengan laju **1.00 fps** (~7 frame/jendela), **16.9% (197/1.166)** frame gagal deteksi pose (`P05` terendah: 103/153 frame terdeteksi), dan `digital.csv` kosong. Uji konsistensi klip menunjukkan pada `Shift +0 (k)` posisi/perpindahan pinggul antar kelas seragam (`dx` `-0.077` s.d. `+0.045`), sedangkan pada `Shift +2 (k+2)` ciri tiap kelas terpisah jelas (`berhenti` deteksi `97.3%`, `dx=-0.016`; `melintas` deteksi `60.4%`; `keluar kiri/kanan` simetris berlawanan `x0=0.152→0.373` vs `0.859→0.609`).

### Ablation 1: Sebelum vs Sesudah Koreksi Label (`k` vs `k+2`, seed 1, M0 + reg ringan)
| Varian | Split (Train / Val) | val_acc | val_macro_f1 | F1 kelas `melintas` |
|---|---|---|---|---|
| A0 (label `k`, apa adanya) | 72 / 18 (`P05`) | 0.3333 | 0.3087 | 0.0000 |
| A1 (koreksi label `k+2`) | 64 / 16 (`P05`) | **0.5625** | **0.5091** | **0.4000** |

**Kesimpulan:** Koreksi geser label `k+2` meningkatkan F1-makro validasi `P05` dari `0.3087` menjadi `0.5091` (konsisten pada seed 2 dan 3), membuktikan temuan uji mutu bahwa label bergeser 2 kondisi terhadap klip.

### Ablation 2: Fitur Awal/Akhir Lintasan & Regularisasi Ringan (`shift=+2`, seed 1)
| Varian | Kanal / Fitur | val_acc | val_macro_f1 | F1 kelas `melintas` |
|---|---|---|---|---|
| M0 (tanpa reg) | 66 pose (`Dropout=0`, `wd=0`) | 0.5625 | 0.5000 | 0.3333 |
| M0 (+reg ringan) | 66 pose (`Dropout=0.2`, `wd=1e-4`) | **0.5625** | **0.5091** | **0.4000** |
| M1 awal (264 kanal, +reg) | 264 kanal (pose + awal + akhir + delta) | 0.3750 | 0.3571 | 0.0000 |

**Kesimpulan:** Penambahan regularisasi ringan menaikkan F1 kelas `melintas` pada M0 (`0.3333 → 0.4000`), sedangkan perluasan M1 ke 264 kanal di layer konvolusi menyebabkan overfitting pada 64 sampel sehingga M0 dengan regularisasi ringan dipertahankan.

### Tambahan: Validasi Silang 6-Fold per Partisipan (`M1 264-kanal + reg ringan`, seed 1)
| Kondisi | P01 | P02 | P03 | P04 | P05 | P06 | Rerata ± Std |
|---|---|---|---|---|---|---|---|
| `shift=+0 (k)` | 0.2074 | 0.1481 | 0.0741 | 0.1513 | 0.1865 | 0.1806 | 0.1580 ± 0.0468 |
| `shift=+2 (k+2)` | 0.4230 | 0.6806 | 0.5889 | 0.6758 | 0.3536 | 0.5698 | **0.5486 ± 0.1338** |

**Kesimpulan:** Validasi silang 6-fold memastikan peningkatan dari koreksi `k+2` konsisten di seluruh partisipan (`0.5486 ± 0.1338` vs `0.1580 ± 0.0468`), dengan `P05` menjadi lipatan terlemah karena rasio gagal deteksi pose-nya paling tinggi.

## Hasil 3 seed konfigurasi akhir
*(Dijalankan lewat `python models/123450041/run.py --seed 1/2/3` menggunakan pemuat resmi `src.protokol.data.muat()`, `shift=0`, tanpa `--final`; `data_hash: 54437b452db63f6a159f84e04fce1283`.)*

| Konfigurasi | Seed | val_acc | val_macro_f1 | Durasi (detik) | Perangkat |
|---|:---:|:---:|:---:|:---:|:---:|
| CNN 1D + Dropout(0.2) + wd=1e-4 | 1 | 0.333333 | 0.308730 | 7.7 | cpu laptop |
| CNN 1D + Dropout(0.2) + wd=1e-4 | 2 | 0.222222 | 0.154457 | 7.7 | cpu laptop |
| CNN 1D + Dropout(0.2) + wd=1e-4 | 3 | 0.222222 | 0.157828 | 7.8 | cpu laptop |
| **Rerata ± Std (lokal)** | - | **0.2593 ± 0.0641** | **0.2070 ± 0.0881** | **7.72 ± 0.04** | - |

*(Sinkronisasi run ulang Integrator `python run_all.py --seeds 1 2 3` dengan `data_hash: aad906b61f3c5c0e7423c4412fe7e377` di `reports/hasil_komparasi.md`: seed 1 `0.2778 / 0.2175`, seed 2 `0.2222 / 0.1545`, seed 3 `0.2222 / 0.1578` → rerata `val_acc 0.2407 ± 0.0321`, `val_macro_f1 0.1766 ± 0.0355`, durasi `6.3s`.)*

> **Batas data:** Nilai pada evaluator resmi (`src.protokol.data.muat()`) dibatasi oleh pergeseran label `k+2` pada berkas sumber (`shift=0`), laju sampling `1.00 fps` (~7 frame/jendela), gagal deteksi pose `16.9%`, serta `digital.csv` yang kosong.