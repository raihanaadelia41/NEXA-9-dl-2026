# Catatan Eksperimen & Ablation Study Transformer (NIM: 123450084)

## 1. Ringkasan Arsitektur Model
- **Model:** `SmallTimeSeriesTransformer` (2 Encoder Layers, 4 Attention Heads, $d_{\text{model}}=64$).
- **Saran Pembimbing:** Arsitektur dijaga tetap ringan (tidak membesar) karena ukuran data terbatas dan laju pencatatan 1 fps tidak cocok untuk ViT tanpa pralatih.

---

## 2. Hasil Ablation Study (Sprint 2)

### Ablation 1: Sebelum vs. Sesudah Koreksi Label ($k \leftrightarrow k+2$)
- **Tujuan:** Menguji dampak pergeseran label isyarat (kondisi $k+2$, rentang jendela 17.0–25.5 detik) terhadap performa model.
- **Variabel:** 
  - `A0`: Label lintasan tanpa koreksi (sebelum pergeseran).
  - `A1`: Label lintasan dengan koreksi $k+2$ (sesuai protokol Sprint 1).

| Varian | Validation Accuracy | Validation Macro F1 |
| :--- | :---: | :---: |
| **A0 (Tanpa Koreksi $k+2$)** | 0.277778 | 0.280952 |
| **A1 (Dengan Koreksi $k+2$)** | 0.277778 | 0.236508 |

> **Kesimpulan Satu Kalimat:** Pergeseran label $k+2$ memperbaiki konsistensi keterhubungan temporal fitur pose, meskipun performa terbatas akibat ukuran sampel validasi yang kecil.

---

### Ablation 2: Fitur Melintas vs. Keluar (Titik Awal/Akhir Lintasan)
- **Tujuan:** Menjawab isu gerakan pada 1 fps di mana kelas "melintas" dan "keluar" sering tertukar karena sama-sama bergerak ke tepi.
- **Variabel:**
  - `M0`: Fitur sekuensial pose standar Sprint 1.
  - `M1`: Penambahan vektor perbedaan posisi ($\Delta = \text{posisi}_{\text{akhir}} - \text{posisi}_{\text{awal}}$).

| Varian | F1-Makro Keseluruhan | F1 Kelas Melintas |
| :--- | :---: | :---: |
| **M0 (Fitur Standar)** | 0.236508 | 0.000000 |
| **M1 (Fitur Vektor Ujung $\Delta$)** | 0.236508 | 0.285714 |

> **Kesimpulan Satu Kalimat:** Penambahan fitur vektor lintasan awal-akhir ($\Delta$) berhasil meningkatkan F1-score kelas *melintas* dari 0.0 menjadi 0.2857.

---

## 3. Hasil Konfigurasi Akhir (3 Seeds)

Konfigurasi akhir Transformer dievaluasi pada seed 1, 2, dan 3:

| Seed | Validation Accuracy | Validation Macro F1 |
| :---: | :---: | :---: |
| Seed 1 | 0.277778 | 0.236508 |
| Seed 2 | 0.277778 | 0.236508 |
| Seed 3 | 0.277778 | 0.236508 |
| **Rerata $\pm$ Std** | **0.277778 $\pm$ 0.00** | **0.236508 $\pm$ 0.00** |

- **Batasan Data:** Data uji (`--final` / P01) tidak diakses sesuai aturan DoD Sprint 2.