# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mlp dosen | 1 | 0.1667 | 0.0476 | — | 0 | cpu laptop |
| 123450015 | tl | 1 | 0.1111 | 0.0972 | nan | 27 | cpu laptop |
| 123450015 | tl | 2 | 0.2222 | 0.1984 | nan | 18 | cpu laptop |
| 123450015 | tl | 3 | 0.0556 | 0.0556 | nan | 17 | cpu laptop |
| 123450041 | cnn | 1 | 0.2778 | 0.2175 | nan | 7 | cpu laptop |
| 123450041 | cnn | 2 | 0.2222 | 0.1545 | nan | 6 | cpu laptop |
| 123450041 | cnn | 3 | 0.2222 | 0.1578 | nan | 6 | cpu laptop |
| 123450084 | trf | 1 | 0.2222 | 0.1806 | nan | 10 | cpu laptop |
| 123450084 | trf | 2 | 0.3333 | 0.3106 | nan | 10 | cpu laptop |
| 123450084 | trf | 3 | 0.3889 | 0.3722 | nan | 11 | cpu laptop |

## Ringkasan Rerata ± Simpangan Baku (3 Seed, `data_hash: aad906b61f3c5c0e7423c4412fe7e377`)

| NIM | Jalur / Model | Seed | `val_acc` (Rerata ± Std) | `val_macro_f1` (Rerata ± Std) | Durasi (s) | Keterangan |
|---|---|---:|---|---|---:|---|
| `baseline` | MLP dosen (`src.common.baseline`) | 1 | 0.1667 | 0.0476 | 0.3 | Baseline starter |
| `non-dl` | Random Forest (`src.pembanding_non_dl`) | 1–3 | 0.0741 ± 0.0641 | 0.0642 ± 0.0556 | 1.5 | Batas bawah non-DL tim |
| `123450015` | `tl` (ResNet-18 M1) | 1–3 | 0.1296 ± 0.0848 | 0.1171 ± 0.0734 | 20.7 | Lengkap 3 seed & ablation |
| `123450041` | `cnn` (CNN 1D B-min) | 1–3 | 0.2407 ± 0.0321 | 0.1766 ± 0.0355 | 6.3 | Lengkap 3 seed & ablation (Purwarupa ONNX) |
| `123450084` | `trf` (SmallTimeSeriesTransformer) | 1–3 | 0.3148 ± 0.0849 | 0.2878 ± 0.0978 | 10.3 | Lengkap 3 seed |
| `122450045` | `rnn` (BiGRU) | 1 | 0.1667 | 0.1583 | 26.5 | Hanya Sprint 1 (belum ada PR Sprint 2; dikecualikan di `run_all.py`) |
