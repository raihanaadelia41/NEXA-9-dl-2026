# Catatan Sesi Perekaman Meja — Tim 9

- **Nama Sesi / Arsip**: `tim09_web-20261117-171532-679f.tar` (tanggal rekam: 2026-11-17)
- **Format Data Visual**: Kumpulan citra berurutan di folder `kamera/` (640×480 setiap 0,1 detik) yang diindeks di `kamera_index.csv` (bukan video MP4), diekstrak menjadi fitur pose di `pose.csv`.
- **Jumlah Kondisi**: 108 kondisi (6 partisipan P01–P06 × 6 lintasan × 3 ulangan; seluruh kombinasi lengkap 3 ulangan).
- **Kondisi yang Dikeluarkan**: `0 kondisi` — seluruh 108 kondisi memiliki timestamp valid (durasi konsisten ~8,00 detik per kondisi) dan data pose/citra utuh sehingga tidak ada kondisi yang dikeluarkan.
- **Pemeriksaan Mutu**:
  - **Pemeriksaan umum**: `label.csv` berisi 108 baris lengkap (0 NaN pada kolom identitas, timestamp, `suhu_C`, dan `lux`); durasi tiap kondisi konsisten 8,0001–8,0009 detik; sinkronisasi waktu terekam di `jam.csv` (20 titik).
  - **Pemeriksaan visual**: Citra pada `kamera/` dari awal, tengah, dan akhir sesi diperiksa jelas, tidak gelap/buram, dan partisipan masuk bingkai.
  - **Pemeriksaan khusus (PIR & sensor pintu)**: Pada sesi ini `digital.csv` hanya berisi header (0 baris rekaman) dan kolom `pintu_awal`/`pintu_akhir` di `label.csv` bernilai NaN (108/108), sehingga sinyal PIR dan sensor pintu tidak terekam. Sebagai mitigasi, seluruh pipeline pemodelan tim menggunakan fitur visual `pose.csv`.
  - **Konsistensi `data_hash`**: Seluruh anggota tim menggunakan `data_hash` (SHA-256 `label.csv`) yang sama: `2b0c65b7fa8422037dd4d62af43430911de378ec7b85432504dd320a26915a41` yang ditetapkan pada `data/MANIFEST.json`.