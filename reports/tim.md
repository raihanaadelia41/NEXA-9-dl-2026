# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi lima model (+ baseline): val_acc dan val_macro_f1 rerata ± sb dari 3 seed,
jumlah parameter, durasi, test_acc (sekali). Satu analisis kesalahan per model (kelas yang
sering tertukar).

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

### Purwarupa B-min (Sprint 2 — Jalur Terpilih: CNN 1D ONNX)
- **Alasan pemilihan:** **CNN 1D** (`123450041`, B-min: `Conv1d 32→64 + Dropout(0.2)`) dipilih karena unggul pada keseimbangan akurasi dan efisiensi: pada evaluator resmi 3 seed (`shift=0`) meraih `val_macro_f1 = 0.2070 ± 0.0881` (`val_acc = 0.2593 ± 0.0641`), dan pada uji label sinkron `k+2` meraih `val_macro_f1 = 0.5091` dengan **F1 kelas `melintas` = `0.4000`** (lebih tinggi dari TL `0.3333` dan RF `0.2857`).
- **Artefak & metrik perangkat:** Diekspor ke `purwarupa/cnn1d.onnx` (ukuran **51.71 KB**, ditambah `purwarupa/norm_stats.npz` **1.00 KB**) dengan skrip inferensi `purwarupa/inferensi.py` dan latensi **0.118 ms / klip** di CPU (`onnxruntime` `CPUExecutionProvider`).
- **Batas berlaku:** Model memproses urutan pose 33 landmark (`1.00 fps`, ~7 frame/jendela); di lapangan tetap memerlukan ekstraktor pose yang stabil dan sinkronisasi jendela terhadap `k+2`.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.
