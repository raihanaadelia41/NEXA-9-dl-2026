# Catatan model 123450015 (Transfer Learning — ResNet-18)

## Audit Mutu Data & Ekstraksi Pose (Sprint 1)
- **Ekstraksi pose:** `pose.csv` berisi 33 landmark tubuh (format MediaPipe Pose, 66 kolom koordinat `x0, y0, ..., x32, y32`) sebanyak **1.166 frame** dengan laju **1.00 fps** (~7 frame per jendela), serta `digital.csv` kosong (0 baris).
- **Rasio gagal deteksi pose:** **16.90% (197/1.166 frame)** bernilai nol/gagal deteksi di seluruh dataset (`P05` memiliki deteksi paling sedikit: 103/153 frame terdeteksi).
- **Temuan pergeseran label (`k` vs `k+2`):** Pada kondisi `shift=0 (k)` klip dan label tidak sinkron, sedangkan pada `shift=+2 (k+2)` pola gerak antar-kelas terpisah konsisten (sehingga performa model naik jauh di atas acak ~0.17).

## Alasan optimizer
* **Optimizer yang dipilih:** `Adam` (`lr=0.001`, `weight_decay=1e-4`).
* **Alasan pemilihan:**
  Pada skema *Transfer Learning* dengan backbone ResNet-18 yang dibekukan (*frozen*), hanya head klasifikasi (`Dropout(0.3)` + `Linear(512 -> 6)`) yang dilatih. `Adam` memberikan pembaruan laju pembelajaran adaptif per parameter sehingga konvergensi cepat dan stabil pada data latih berukuran kecil (64–72 jendela).
* **Scheduler:** `StepLR` (`step_size=8`, `gamma=0.5`) untuk menurunkan laju pembelajaran bertahap selama 25 epoch agar tidak *overshooting*.

## Regularisasi
1. **Backbone Freezing:** Membekukan seluruh parameter konvolusional ResNet-18 pralatih (`param.requires_grad = False`) untuk mencegah *catastrophic forgetting* dan overfitting pada data kecil.
2. **Dropout (`p=0.3`):** Ditambahkan tepat sebelum layer `Linear(512 -> 6)` pada head klasifikasi untuk mengurangi ketergantungan pada fitur tunggal dari embedding ResNet-18.
3. **Weight Decay (`1e-4`):** Regularisasi L2 pada `Adam` untuk membatasi magnitudo bobot head classifier.
4. **Representasi Citra 3-Channel Gerak (M1):** Memetakan urutan pose menjadi citra 3-channel `(64×64)` berisi `[posisi ternormalisasi, kecepatan antar-frame dX, perpindahan neto dari awal jendela X-X0]` agar selaras dengan input RGB ResNet-18.

## Pencarian hyperparameter & perbandingan Sprint 1 → Sprint 2

| Percobaan | Representasi Input | LR | Batch | Epoch | Regularisasi | `val_acc` (`P05`, s=1) | `val_macro_f1` (`P05`, s=1) |
|---|---|---:|---:|---:|---|---:|---:|
| H1 (Sprint 0) | 1-ch repeat 3x (min-max) | 0.01 | 32 | 15 | Tanpa scheduler | — | — |
| M0 (Sprint 1) | 1-ch repeat 3x (min-max) | 0.001 | 32 | 20 | `StepLR(5, 0.5)`, `wd=1e-4` | 0.0556 | 0.0556 |
| **M1 (Terpilih)** | **3-ch `[pos, vel, disp]`** | **0.001** | **16** | **25** | **`Dropout(0.3)` + `StepLR(8, 0.5)` + `wd=1e-4`** | **0.1111** | **0.0972** |

## Ablation (>= 2)

*(Semua eksperimen ablation dijalankan lewat `python models/123450015/ablation.py` menggunakan 1 seed pada data primer `pose.csv`.)*

### 1. Sebelum vs Sesudah Koreksi Label (`k` vs `k+2`, M1, seed 1)
| Varian | Split (Train / Val `P05`) | `val_acc` | `val_macro_f1` | F1 kelas `melintas` |
|---|---|---:|---:|---:|
| A0 (label `k`, apa adanya) | 72 / 18 | 0.1111 | 0.0972 | 0.3333 |
| **A1 (koreksi label `k+2`)** | **64 / 16** | **0.5000** | **0.4397** | **0.3333** |

**Kesimpulan:** Koreksi geser label `k+2` menaikkan F1-makro ResNet-18 (M1) dari di bawah acak (`0.0972`) menjadi `0.4397`, membuktikan ketidaksinkronan label 2 kondisi pada data Sprint 1.

### 2. Melintas vs Keluar: Fitur Sprint 1 (`M0`) vs Fitur Gerak & Awal/Akhir (`M1`, seed 1)
| Varian | Deskripsi Input & Head | Kondisi `shift=+2` (`val_macro_f1`) | Kondisi `shift=+2` (**F1 `melintas`**) | Kondisi `shift=0` (`val_macro_f1`) |
|---|---|---:|---:|---:|
| M0 (Sprint 1) | 1-ch min-max diulang 3x, `Linear` | 0.1680 | 0.0000 | 0.0556 |
| **M1 (Sprint 2)** | **3-ch `[posisi, kecepatan dX, perpindahan X-X0]` + `Dropout(0.3)`** | **0.4397** | **0.3333** | **0.0972** |

**Kesimpulan:** Memecah 3 channel ResNet-18 menjadi posisi, kecepatan antar-frame, dan perpindahan awal-akhir jendela meningkatkan F1 kelas `melintas` dari `0.0000` menjadi `0.3333` pada `shift=+2` sekaligus menggandakan F1-makro pada evaluator resmi (`0.0556 → 0.0972`).

### 3. Tambahan: Validasi Silang 6-Fold per Partisipan (`M1`, seed 1)
| Kondisi | P01 | P02 | P03 | P04 | P05 | P06 | Rerata ± Std |
|---|---:|---:|---:|---:|---:|---:|---:|
| `shift=0 (k)` | 0.2619 | 0.0417 | 0.0476 | 0.2286 | 0.1310 | 0.2750 | 0.1643 ± 0.0963 |
| **`shift=+2 (k+2)`** | **0.4556** | **0.4675** | **0.4960** | **0.3563** | **0.3504** | **0.4258** | **0.4253 ± 0.0549** |

**Kesimpulan:** Validasi silang 6-fold memastikan perbaikan koreksi `k+2` konsisten di seluruh partisipan (`0.4253 ± 0.0549` vs `0.1643 ± 0.0963`), dengan `P05` menjadi salah satu lipatan terlemah karena rasio gagal deteksi pose-nya paling tinggi.

## Hasil 3 seed konfigurasi akhir
*(Dijalankan lewat `python models/123450015/run.py --seed 1/2/3` menggunakan pemuat resmi `src.protokol.data.muat()`, `shift=0`, tanpa `--final`; `data_hash: 54437b452db63f6a159f84e04fce1283`.)*

| Konfigurasi | Seed | `val_acc` | `val_macro_f1` | Durasi (detik) | Perangkat |
|---|:---:|:---:|:---:|:---:|:---:|
| ResNet-18 (frozen) + M1 + Dropout(0.3) | 1 | 0.111111 | 0.097222 | 8.2 | cpu laptop |
| ResNet-18 (frozen) + M1 + Dropout(0.3) | 2 | 0.222222 | 0.198413 | 8.9 | cpu laptop |
| ResNet-18 (frozen) + M1 + Dropout(0.3) | 3 | 0.055556 | 0.055556 | 17.6 | cpu laptop |
| **Rerata ± Std** | - | **0.1296 ± 0.0849** | **0.1171 ± 0.0735** | **11.6 ± 5.2** | - |

> **Batas data:** Pada evaluator resmi (`src.protokol.data.muat()`, `shift=0`), kinerja seluruh model termasuk TL dibatasi oleh pergeseran label `k+2` pada sumber data, laju sampling `1.00 fps` (~7 frame per jendela), gagal deteksi pose `16.90%` (terburuk di `P05`), `digital.csv` yang kosong, serta jumlah sampel validasi `P05` yang kecil (18 jendela).
