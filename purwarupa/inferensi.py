"""Skrip inferensi ringan ONNX CPU & benchmark Purwarupa B-min (#26).

Mengukur:
1. Ukuran berkas ONNX (KB).
2. Latensi inferensi 1 klip di CPU (ms).
3. Menampilkan 5 contoh inferensi pada data validasi P05 (sudah dikoreksi k+2,
   bukan data uji P06), termasuk contoh kelas `melintas tanpa berhenti`.

Jalankan:
    python purwarupa/inferensi.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(AKAR / "models" / "123450015"))

from ablation import ID_MELINTAS, KELAS, muat_data_shift  # noqa: E402


def main() -> None:
    onnx_path = AKAR / "purwarupa" / "cnn1d.onnx"
    stats_path = AKAR / "purwarupa" / "norm_stats.npz"

    stats = np.load(stats_path)
    mean, std = stats["mean"], stats["std"]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # Muat data validasi P05 (bukan uji P06!) dengan koreksi label k+2
    X_all, y_all, p_all = muat_data_shift(shift=2)
    m_va = p_all == "P05"
    X_va, y_va = X_all[m_va], y_all[m_va]

    # Praproses (normalisasi + ubah ke (N, F, T))
    X_va_n = ((X_va - mean) / std).astype(np.float32)
    X_va_onnx = np.transpose(X_va_n, (0, 2, 1))  # (N, 66, 70)

    # Ukur ukuran berkas
    ukuran_kb = onnx_path.stat().st_size / 1024.0

    # Ukur latensi 1 klip di CPU (10 warmup + 200 run)
    klip_satu = X_va_onnx[:1]
    for _ in range(10):
        sess.run(None, {input_name: klip_satu})

    t0 = time.perf_counter()
    for _ in range(200):
        sess.run(None, {input_name: klip_satu})
    latensi_ms = ((time.perf_counter() - t0) / 200.0) * 1000.0

    # Prediksi seluruh validasi P05
    logits = sess.run(None, {input_name: X_va_onnx})[0]
    preds = logits.argmax(axis=1)

    print(f"Ukuran ONNX     : {ukuran_kb:.2f} KB ({onnx_path.relative_to(AKAR)})")
    print(f"Latensi CPU     : {latensi_ms:.3f} ms / klip")

    # Pilih 5 contoh klip validasi P05 yang beragam, wajib memuat kelas 'melintas'
    idx_melintas = [i for i in range(len(y_va)) if y_va[i] == ID_MELINTAS]
    dipilih = []
    if idx_melintas:
        # Utamakan contoh melintas yang benar jika ada
        benar_mel = [i for i in idx_melintas if preds[i] == y_va[i]]
        dipilih.append(benar_mel[0] if benar_mel else idx_melintas[0])

    # Tambahkan kelas lain yang bervariasi hingga total 5 klip
    kelas_terwakili = {int(y_va[i]) for i in dipilih}
    for i in range(len(y_va)):
        if len(dipilih) >= 5:
            break
        if int(y_va[i]) not in kelas_terwakili and preds[i] == y_va[i]:
            dipilih.append(i)
            kelas_terwakili.add(int(y_va[i]))
    for i in range(len(y_va)):
        if len(dipilih) >= 5:
            break
        if i not in dipilih:
            dipilih.append(i)

    print("\n=== 5 Contoh Inferensi Data Validasi P05 (label koreksi k+2) ===")
    print("| Klip P05 | Label Asli (k+2) | Prediksi ONNX | Status |")
    print("|---:|---|---|---|")
    for idx in dipilih:
        lbl_str = KELAS[int(y_va[idx])]
        pred_str = KELAS[int(preds[idx])]
        status = "Benar" if preds[idx] == y_va[idx] else "Salah"
        print(f"| P05-{idx + 1:02d} | {lbl_str} | {pred_str} | {status} |")


if __name__ == "__main__":
    main()
