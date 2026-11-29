# Bukti Persiapan Pengambilan Data — Tim 9

**Judul Kasus:** Arah Gerak Keluar-Masuk di Depan Meja  
**Rencana Eksperimen:** `t09-arah-gerak.yaml` (`seed: 1009`, `ulangan: 3`, `durasi_kondisi_detik: 8`, `jeda_detik: 4`)  
**Pembimbing:** Ahmad Luky Ramdani

**Anggota Tim & Peran:**
- Eka Fidiya Putri (`122450045`) — Operator Perekam
- Lidia Natasyah Marpaung (`123450015`) — Operator Alat
- Raihana Adelia Putri (`123450041`) — Koordinator Partisipan (Penjaga Bingkai/Suara)
- Aisyah Musfirah (`123450084`) — Pencatat Kejadian

---

## 1. Bukti Gladi Simulasi (`meja.py --simulasi`)

- **Perintah yang dijalankan:**
  `python meja.py --simulasi jalankan ../rencana/t09-arah-gerak.yaml`
- **Hasil:**
  - Skrip terbaca tanpa galat dan mencetak **108 kondisi** (6 partisipan `P01`–`P06` × 6 lintasan × 3 ulangan).
  - Folder sesi simulasi terbentuk lengkap dan telah dibagikan kepada Penjaga Data untuk pengujian pipeline pemotong jendela serta model baseline.
- **Lampiran bukti (screenshot terminal & folder sesi simulasi):**
  - Tautan Google Drive: (https://drive.google.com/drive/folders/16N9KS0YmaCIbVXFEXoXT2vBtsa5E_CWF?usp=sharing)

---

## 2. Bukti Kesiapan Bahan Slot

Seluruh perlengkapan lapangan yang disyaratkan pada protokol telah disiapkan sebelum slot pengambilan data:

| Bahan | Keterangan | Status |
|---|---|---|
| Selotip Warna 1 (`<Warna 1>`) | Penanda titik mulai **luar bingkai kiri** (*masuk dari kiri*, opsi awal *melintas/berhenti di meja*) | Siap |
| Selotip Warna 2 (`<Warna 2>`) | Penanda titik mulai **luar bingkai kanan** (*masuk dari kanan*, opsi awal *melintas/berhenti di meja*) | Siap |
| Selotip Warna 3 (`<Warna 3>`) | Penanda titik mulai **depan meja** (*keluar ke kiri*, *keluar ke kanan*) | Siap |
| Formulir persetujuan partisipan | Untuk 6 partisipan (`P01`–`P06`) | Siap |
| Lembar catatan sesi & pulpen | Pencatatan nomor kondisi, jenis gangguan, dan jam kejadian | Siap |

- **Lampiran bukti (foto perlengkapan / penandaan titik mulai):**
  - Tautan Google Drive: (https://drive.google.com/drive/folders/16N9KS0YmaCIbVXFEXoXT2vBtsa5E_CWF?usp=sharing)
---

## 3. Bukti Latihan Kering (*Dry Run*)

- **Waktu pelaksanaan:** `<Selasa, 17 November 2026, 17.15>`
- **Anggota yang hadir:**
  - Lidia Natasyah Marpaung (`123450015`)
  - Raihana Adelia Putri (`123450041`)
  - Aisyah Musfirah (`123450084`)
  - *(Eka Fidiya Putri `122450045` tidak hadir saat latihan kering; tugas operator perekam dirangkap sementara saat latihan agar alur tetap teruji.)*
- **Rangkaian latihan yang diuji:**
  1. Koordinator membacakan definisi operasional 6 lintasan (*masuk dari kiri*, *keluar ke kiri*, *masuk dari kanan*, *keluar ke kanan*, *melintas tanpa berhenti*, *berhenti di meja*) dan memberi aba-aba posisi awal.
  2. Peraga melakukan setiap lintasan dengan kecepatan wajar dalam durasi **8 detik** penuh dan berpindah titik mulai selama jeda **4 detik**.
  3. Operator alat berlatih menutup kembali pintu kotak pada jeda setelah kondisi *"berhenti di meja"*.
  4. Pencatat berlatih mencatat nomor kondisi dan jenis gangguan pada lembar sesi.
- **Catatan penyesuaian dari latihan:** `<penyesuaian jarak titik selotip di luar bingkai kiri/kanan dan penyelarasan aba-aba posisi awal saat jeda 0.5-3 detik>`
- **Lampiran bukti (foto/video latihan kering & catatan sesi):**
  - Tautan Google Drive: (https://drive.google.com/drive/folders/16N9KS0YmaCIbVXFEXoXT2vBtsa5E_CWF?usp=sharing)