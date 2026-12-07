# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline (Batas Bawah Non-DL, RF 3-seed) | random forest | 1–3 | 0.0741 ± 0.0641 | 0.0642 ± 0.0556 | — | 1.5 | cpu laptop |
| 123450015 | tl (3-seed) | 1–3 | 0.1296 ± 0.0849 | 0.1171 ± 0.0735 | — | 11.6 | cpu laptop |
| 123450041 | cnn | 1 | 0.2222 | 0.1852 | nan | 9 | cpu laptop |
| 123450084 | trf | 1 | 0.2222 | 0.1806 | nan | 10 | cpu laptop |
