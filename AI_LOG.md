# AI_LOG — Tim 9 (NEXA-9)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, Antigravity, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-10-29 | 123450041 | AI Assistant | Perancangan jalur CNN 1D untuk klasifikasi urutan pose, PIR, dan sensor pintu pada kasus arah gerak di depan meja | Menyesuaikan rancangan CNN dengan karakteristik data sekuensial, enam kelas gerakan, evaluasi F1-macro, serta kebutuhan implementasi pada perangkat laptop |
| 2026-10-30 | 123450041 | AI Assistant | Penyusunan dan pelengkapan dokumentasi AI_LOG serta Log Sprint 0 dan rencana Sprint 1–2 | Menyesuaikan isi dokumentasi dengan pembagian tugas jalur CNN dan tahapan pengerjaan capstone Tim 9 |
| 2026-11-12 | 123450015 | AI Assistant | kerangka awal `models/123450015/run.py` (MobileNetV3) | sesuaikan input sekuens ke citra & sambungkan ke `src.protokol.data.muat()` |
| 2026-11-20 | 123450015 | AI Assistant | pindah ke ResNet-18, `catatan.md`, & `run_all.py` | bekukan backbone, sambungkan ke `src.common.evaluate`, atur filter `run_all.py` |
| 2026-11-24 | 123450015 | AI Assistant | pembanding non-DL `src/pembanding_non_dl.py` (Random Forest) | tambah fitur kecepatan/percepatan & pisahkan dari `src/common/baseline.py` |
| 2026-11-25 | 123450041 | AI Assistant | Diagnosis error run data primer, penyelarasan kontrak `src/protokol/data.py`, `data/MANIFEST.json`, serta perbaikan `models/123450041/run.py` (urutan impor `torch`, regularisasi `Dropout` + `weight_decay`, dan encoding evaluator) | Memasang dependensi `requirements.txt` ke `.venv` secara mandiri, dan memverifikasi ulang run `seed 1` sebelum merge PR #21 |
| 2026-11-26 | 123450015 | AI Assistant | run data primer `pose.csv`, laporan individu, & `unpack muat()` `123450084` | sesuaikan tabel hasil seed 1, perbandingan baseline, dan 6 keluaran `muat()` |
| 2026-11-26 | 123450041 | AI Assistant | Penyusunan ringkasan Log Sprint 1 untuk jalur CNN 1D | Menyesuaikan kalimat pada bagian Selesai agar lebih ringkas, menghilangkan penyebutan peran, dan menekankan koordinasi pengambilan data, perbaikan data loader, serta hasil metrik validasi |
| 2026-11-28 | 123450015 | Antigravity | debugging Git, cek hash `MANIFEST`, & evaluasi `123450084` | atasi CRLF/LF, arahkan `123450084` ke `src.common.evaluate`, verifikasi `run_all.py --seeds 1` |
| 2026-12-07 | 123450041 | AI Assistant | Audit mutu data Sprint 1 (`audit_data.py`), skrip ablation `k+2` & fitur awal/akhir + 6-fold CV (`ablation.py`), regularisasi ringan di `run.py`, serta penyusunan `catatan.md` | Menjalankan skrip audit & ablation untuk 3 seed, memverifikasi evaluasi 3 seed pada `run.py`, serta menyesuaikan urutan bagian `catatan.md` |