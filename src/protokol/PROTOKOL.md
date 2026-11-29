# Protokol evaluasi tim — Tim 9 (t09-arah-gerak)

Diisi Penjaga Data & Evaluasi pada Sprint 0, digabung ke `main` lewat *pull request* yang
disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request*
baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Klasifikasi 6 lintasan arah gerak keluar-masuk di depan meja (`t09-arah-gerak`) |
| Sumber dataset | Data primer sesi meja Tim 9 (`tim09_web-20261117-171532-679f.tar`, tanggal rekam 2026-11-17) dan sesi simulasi (`meja.py --simulasi`) |
| Jenis tugas (`TUGAS`) | klasifikasi |
| Target / label | 6 kelas lintasan (`masuk dari kiri`, `keluar ke kiri`, `masuk dari kanan`, `keluar ke kanan`, `melintas tanpa berhenti`, `berhenti di meja`) |
| Ukuran data latih / validasi / uji | 72 / 18 / 18 (total 108 kondisi: 6 partisipan × 6 lintasan × 3 ulangan) |
| Cara split | Pemisahan per partisipan (*participant-wise split*, beku): latih `P01`–`P04` (72), validasi `P05` (18), uji `P06` (18). Diverifikasi dengan `assert` agar tidak ada irisan partisipan (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`). |
| Metrik utama untuk komparasi | macro-F1 (F1-makro) |
| Praproses yang sama untuk semua model | 1) Buang 1 detik pertama setiap kondisi (`t0 = t_mulai_host + 1.0` hingga `t1 = t_selesai_host`); 2) Panjang jendela diseragamkan menjadi 70 timestep; 3) Normalisasi (*standardization*: `mean` dan `std`) dihitung hanya dari data latih (`X_train`) lalu diterapkan ke `X_val` dan `X_test`. |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop (atau yang disetujui pembimbing) |
| Evaluasi data uji | sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) |
| `data_hash` saat dibekukan | `2b0c65b7fa8422037dd4d62af43430911de378ec7b85432504dd320a26915a41` (SHA-256 `data/sesi_tim09/label.csv`, sama dengan `data/MANIFEST.json`) |

Disetujui pembimbing pada: *(isi tautan pull request setelah PR dibuat)*
