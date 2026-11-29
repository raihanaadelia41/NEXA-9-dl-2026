# AI_LOG — Tim 9 (NEXA-9)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, Antigravity, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-12 | 123450015 | AI Assistant | kerangka awal `models/123450015/run.py` (MobileNetV3) | sesuaikan input sekuens ke citra & sambungkan ke `src.protokol.data.muat()` |
| 2026-11-20 | 123450015 | AI Assistant | pindah ke ResNet-18, `catatan.md`, & `run_all.py` | bekukan backbone, sambungkan ke `src.common.evaluate`, atur filter `run_all.py` |
| 2026-11-24 | 123450015 | AI Assistant | pembanding non-DL `src/pembanding_non_dl.py` (Random Forest) | tambah fitur kecepatan/percepatan & pisahkan dari `src/common/baseline.py` |
| 2026-11-26 | 123450015 | AI Assistant | run data primer `pose.csv`, laporan individu, & `unpack muat()` `123450084` | sesuaikan tabel hasil seed 1, perbandingan baseline, dan 6 keluaran `muat()` |
| 2026-11-28 | 123450015 | Antigravity | debugging Git, cek hash `MANIFEST`, & evaluasi `123450084` | atasi CRLF/LF, arahkan `123450084` ke `src.common.evaluate`, verifikasi `run_all.py --seeds 1` |
