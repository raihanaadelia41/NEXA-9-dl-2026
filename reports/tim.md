# Laporan tim — Tim 9 (NEXA-9)

Satu dokumen bersama, enam bagian. Angka komparasi utama ditarik dari `results/*/metrics.json` dan `reports/hasil_komparasi.md` (dibangkitkan `python run_all.py --seeds 1 2 3`).

## Ringkasan
- **Kasus:** Klasifikasi 6 lintasan arah gerak keluar-masuk manusia di depan meja (`masuk dari kiri`, `keluar ke kiri`, `masuk dari kanan`, `keluar ke kanan`, `melintas tanpa berhenti`, dan `berhenti di meja`) menggunakan urutan koordinat pose tubuh.
- **Temuan utama Sprint 2:** Pada evaluasi resmi 3 seed (`shift=0`, `data_hash: aad906b61f3c5c0e7423c4412fe7e377`), seluruh model terbatas di sekitar acak (`Transformer` `0.2878 ± 0.0978`, `CNN 1D` `0.1766 ± 0.0355`, `TL ResNet-18` `0.1171 ± 0.0734`, `RF non-DL` `0.0642 ± 0.0556`), namun setelah koreksi sinkronisasi label `k+2` (jendela `17–25,5 s`) F1-makro meningkat tajam menjadi `0.5091` untuk CNN 1D (F1 kelas `melintas` naik dari `0.0000` menjadi `0.4000`), `0.4397` untuk TL ResNet-18, dan `0.6540` untuk Random Forest.

## Protokol
- **Sumber data:** Data primer sesi meja Tim 9 (`tim09_web-20261117-171532-679f`), terdiri dari 108 kondisi (6 partisipan `P01`–`P06` × 6 lintasan × 3 ulangan). Fitur berasal dari `pose.csv` (1.166 frame pada laju aktual `1.00 fps`, 33 landmark = 66 koordinat `x, y`), sedangkan `digital.csv` (PIR dan sensor pintu) kosong 0 baris.
- **Jendela & koreksi protokol:** Setiap kondisi berdurasi 8 detik dengan pembuangan 1 detik awal (`SEQ_LEN = 70` setelah *resampling*). Uji mutu antar-klip menemukan pergeseran label 2 kondisi (`k ↔ k+2`, rentang ~`17–25,5 s`) di dalam blok yang sama (tidak menyeberang blok).
- **Pemisahan data (anti-leakage):** Split tetap per partisipan (`P01`–`P04` latih = 72 jendela pada `shift=0` / 64 pada `k+2`; `P05` validasi = 18 pada `shift=0` / 16 pada `k+2`; `P06` uji = 18 jendela). Untuk mengatasi ukuran validasi 1 orang yang kecil, jalur CNN dan TL juga menjalankan validasi silang 6-fold *leave-one-participant-out*. Data uji (`P06`, flag `--final`) **belum disentuh** di Sprint 2.
- **Metrik & seed:** Metrik utama adalah **F1-makro**, disertai akurasi validasi dan perhatian khusus pada **F1 kelas `melintas tanpa berhenti`**. Evaluasi konfigurasi akhir dijalankan pada 3 seed (`1, 2, 3`) dan dilaporkan sebagai rerata ± simpangan baku.

## Hasil

### 1. Tabel Komparasi Jalur (3 Seed Resmi, `src.protokol.data.muat()`, `shift=0`, `data_hash: aad906b61f3c5c0e7423c4412fe7e377`)
| NIM | Jalur / Model | Parameter | Seed | `val_acc` (Rerata ± Std) | `val_macro_f1` (Rerata ± Std) | Durasi (s) | Keterangan |
|---|---|---:|---:|---|---|---:|---|
| `baseline` | MLP dosen (`src.common.baseline`) | — | 1 | 0.1667 | 0.0476 | 0.3 | Batas bawah starter |
| `non-dl` | Random Forest (`src.pembanding_non_dl`) | — | 1–3 | 0.0741 ± 0.0641 | 0.0642 ± 0.0556 | 1.5 | Pembanding non-DL tim |
| `123450015` | `tl` (ResNet-18 M1, frozen) | 3.078 trainable / 11.179.590 total | 1–3 | 0.1296 ± 0.0848 | 0.1171 ± 0.0734 | 20.7 | Lengkap 3 seed & ablation |
| `123450041` | `cnn` (CNN 1D B-min) | 12.966 | 1–3 | 0.2407 ± 0.0321 | 0.1766 ± 0.0355 | 6.3 | Lengkap 3 seed & ablation (Purwarupa ONNX; latensi `0.118 ms/klip`) |
| `123450084` | `trf` (SmallTimeSeriesTransformer) | 84.550 | 1–3 | 0.3148 ± 0.0849 | 0.2878 ± 0.0978 | 10.3 | Lengkap 3 seed & ablation |
| `122450045` | `rnn` (BiGRU) | 20.362 | 1 | 0.1667 | 0.1583 | 26.5 | Hanya Sprint 1 (belum ada PR Sprint 2; dikecualikan di `run_all.py`) |

### 2. Ringkasan Ablation Tiap Jalur (≥ 2 Ablation, 1 Seed)
| Jalur (NIM) | Ablation 1: Sebelum (`A0: k`) vs Sesudah Koreksi (`A1: k+2`) | Ablation 2: Fitur Awal/Akhir (`M0` vs `M1`) & Regularisasi | Validasi Silang 6-Fold (`k+2`) |
|---|---|---|---|
| **CNN 1D** (`123450041`) | `A0`: F1 `0.3087` → `A1`: F1 **`0.5091`** (`val_acc 0.5625`, F1 `melintas` `0.4000`) | `M0` tanpa reg (`0.5000`, `melintas 0.3333`) vs `M0 + Dropout(0.2)/wd` (**`0.5091`**, `melintas 0.4000`) vs `M1 264-ch` (`0.3571`, overfit) | `0.5486 ± 0.1338` (vs `shift=0`: `0.1580 ± 0.0468`) |
| **TL ResNet-18** (`123450015`) | `A0`: F1 `0.0972` → `A1`: F1 **`0.4397`** (`val_acc 0.5000`) | `M0` 1-ch (`0.1680`, `melintas 0.0000`) vs `M1` 3-ch `[pos, vel, disp] + Dropout(0.3)` (**`0.4397`**, `melintas 0.3333`) | `0.4253 ± 0.0549` (vs `shift=0`: `0.1643 ± 0.0963`) |
| **Transformer** (`123450084`) | `A0`: F1 `0.2810` (`acc 0.2778`) vs `A1`: F1 `0.2365` (`acc 0.2778`) | `M0` standar (`0.2365`, `melintas 0.0000`) vs `M1` vektor ujung $\Delta$ (`0.2365`, `melintas 0.2857`) | — |
| **Non-DL RF** (`123450015`) | `F0` (`shift=0`): F1 `0.1560` → `F0` (`k+2`): F1 **`0.6540`** (`val_acc 0.6250`) | `F0` 5.478 fitur (**`0.6540`**, `melintas 0.2857`) vs `F1` ringkas 528 fitur (`0.4425`); `class_weight="balanced"` mencegah prediksi kolaps pada `shift=0` | — |

### 3. Analisis Kesalahan & Matriks Kebingungan
- **Pada evaluator resmi (`shift=0`, `P05` 18 sampel):** `baseline` memprediksi seluruh 18 sampel ke kelas `berhenti di meja` (`val_acc 0.1667`, `val_macro_f1 0.0476`), sedangkan TL (`0.0556`), CNN (`0.1578`), dan Transformer (`0.3722`) pada seed 3 menyebar prediksi antar kelas namun tetap banyak tertukar karena label tidak sinkron dengan klip.
- **Pada kondisi label sinkron `k+2` (`P05` 16 sampel, CNN 1D seed 1, `val_acc 0.5625`):** Kelas `keluar ke kiri` tepat `3/3` dan `berhenti di meja` tepat `2/3`, tetapi kelas `melintas tanpa berhenti` (`1/3` benar) **tertukar 1 sampel ke `keluar ke kanan` dan 1 sampel ke `keluar ke kiri`**, sementara `keluar ke kanan` (`2/3` benar) tertukar 1 sampel ke `melintas tanpa berhenti`.

## Analisis
- **Fakta eksperimen:**
  1. Pada `pose.csv`, laju aktual adalah **1.00 fps** (~7 frame per jendela) dengan **16.90% (197/1.166)** frame kosong gagal deteksi pose, dan `P05` memiliki deteksi paling sedikit (`103/153` frame).
  2. Pada `shift=0`, perpindahan pinggul rata-rata `dx` antar kelas hampir seragam (`-0.077` s.d. `+0.045`), sedangkan pada `k+2` ciri fisik terpisah jelas (`berhenti`: deteksi `97.3%`, `dx=-0.016`; `melintas`: deteksi terendah `60.4%`; `keluar kiri/kanan`: simetris berlawanan).
  3. Penambahan fitur kecepatan/perpindahan (`M1` 3-ch pada TL dan vektor ujung $\Delta$ pada Transformer) menaikkan F1 `melintas` (`0.0000 → 0.3333` dan `0.0000 → 0.2857`), sementara pada CNN 1D perluasan input 66 → 264 kanal justru menurunkan F1 (`0.5091 → 0.3571`) akibat kelebihan parameter pada 64 sampel latih.
- **Interpretasi:**
  1. Pada `1.00 fps`, lintasan *melintas* dan *keluar ke kiri/kanan* sama-sama memperlihatkan subjek bergerak menuju tepi kamera lalu menghilang dari bingkai, sehingga tanpa posisi awal yang jelas atau frame rate lebih tinggi, keduanya mudah tertukar.
  2. Posisi koordinat pose dalam bingkai ditambah statistik kecepatan dan pergeseran neto sudah membawa sinyal diskriminatif kuat ketika label sinkron (terbukti dari Random Forest `F0` mencapai `0.6540` pada `k+2`), karena lintasan di depan meja punya pola koordinat horizontal `x` yang khas.
  3. Penggunaan titik pose pralatih lebih menjaga privasi dibanding piksel RGB mentah (wajah partisipan tidak ikut disimpan/diproses model) dan memisahkan gerakan tubuh dari warna pakaian atau latar belakang.
- **Dugaan:**
  - *Dugaan:* Kinerja `Transformer` (`0.2878`) yang lebih tinggi dari CNN/TL pada `shift=0` kemungkinan besar merupakan fluktuasi pada sampel validasi tunggal yang kecil (`n_val = 18`), bukan keunggulan representasi, karena secara fisik `shift=0` tidak memiliki keterkaitan arah gerak antar kelas (`dx` seragam) dan pada 6-fold CV `shift=0` model jatuh ke tingkat acak (`~0.16`).

## Rekomendasi
### Purwarupa B-min (Sprint 2 — Jalur Terpilih: CNN 1D ONNX)
- **Alasan pemilihan:** **CNN 1D** (`123450041`, B-min: `Conv1d 32→64 + Dropout(0.2)`) dipilih karena unggul pada keseimbangan akurasi dan efisiensi: pada evaluasi resmi 3 seed (`shift=0`) meraih `val_macro_f1 = 0.1766 ± 0.0355` (`0.2070 ± 0.0881` pada run lokal catatan model; `val_acc = 0.2407 ± 0.0321`), dan pada uji label sinkron `k+2` meraih `val_macro_f1 = 0.5091` dengan **F1 kelas `melintas` = `0.4000`** (lebih tinggi dari TL `0.3333` dan RF `0.2857`). Selain itu, model hanya memproses koordinat sendi (menjaga privasi karena citra wajah tidak masuk ke model purwarupa) dengan jumlah parameter sangat kecil (**12.966 parameter**).
- **Artefak & metrik perangkat:** Diekspor ke `purwarupa/cnn1d.onnx` (ukuran **51.71 KB**, ditambah `purwarupa/norm_stats.npz` **1.00 KB**) dengan skrip inferensi `purwarupa/inferensi.py` dan latensi **0.118 ms / klip** di CPU (`onnxruntime` `CPUExecutionProvider`).
- **Batas berlaku:** Model memproses urutan pose 33 landmark (`1.00 fps`, ~7 frame/jendela); di lapangan tetap memerlukan ekstraktor pose yang stabil dan sinkronisasi jendela terhadap `k+2`.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Raihana Adelia Putri | 123450041 | `cnn` (CNN 1D B-min) | Koordinator Partisipan & tim, audit mutu data `k+2` | Ringkasan, Protokol, Hasil CNN & analisis kesalahan, Analisis |
| Lidia Natasyah Marpaung | 123450015 | `tl` (ResNet-18 frozen) | Analis Utama (pembanding non-DL RF), Integrator (`run_all.py`), Purwarupa ONNX & Portofolio `README.md` | Hasil TL & RF, tabel komparasi 3 seed, Rekomendasi Purwarupa B-min |
| Aisyah Musfirah | 123450084 | `trf` (SmallTimeSeriesTransformer) | Penjaga Data & Evaluasi (`src/protokol/data.py`, `MANIFEST.json`, `CATATAN-SESI.md`) | Protokol & pemeriksaan mutu data sesi meja, Hasil Transformer |
| Eka Fidiya Putri | 122450045 | `rnn` (BiGRU) | Operator Perekam (Sprint 1) | Kontribusi model BiGRU Sprint 1 |

Komponen yang tidak tersedia di Sprint 2: jalur **`rnn` (`122450045`)** baru menyelesaikan run Sprint 1 (`seed 1`: `val_acc 0.1667`, `val_macro_f1 0.1583`) dan belum memiliki PR pembaruan ablation maupun 3 seed di Sprint 2 sehingga dikecualikan dari `run_all.py` dan tidak masuk kandidat ranking B-min Sprint 2.
