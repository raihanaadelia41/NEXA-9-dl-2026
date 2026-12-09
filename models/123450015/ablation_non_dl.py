"""Ablation Pembanding Non-DL (Random Forest) untuk Kartu #23 Sprint 2.

Menguji:
1. Ablation Fitur: F0 (Sprint 1 + flatten mentah) vs F1 (pose awal/akhir + kecepatan + arah, tanpa flatten).
2. Ablation Bobot Kelas: W0 (tanpa bobot / None) vs W1 (class_weight='balanced').
3. Kondisi shift=0 (evaluator resmi) dan shift=+2 (k+2).

Jalankan:
    python models/123450015/ablation_non_dl.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablation import ID_MELINTAS, KELAS, muat_data_shift  # noqa: E402
from src.pembanding_non_dl import ekstraksi_fitur_pose  # noqa: E402


def ekstraksi_fitur_f1(X: np.ndarray) -> np.ndarray:
    """F1: posisi awal, posisi akhir, pergeseran neto, statistik posisi & kecepatan (tanpa flatten)."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    N, T, F = X.shape
    fitur = [
        X[:, 0, :],                  # posisi awal jendela
        X[:, -1, :],                 # posisi akhir jendela
        X[:, -1, :] - X[:, 0, :],    # pergeseran neto (arah masuk/keluar/melintas)
        np.mean(X, axis=1),          # rata-rata posisi
        np.std(X, axis=1),           # sebaran posisi
    ]
    if T > 1:
        v = np.diff(X, axis=1)
        fitur.append(np.mean(v, axis=1))  # rata-rata kecepatan
        fitur.append(np.std(v, axis=1))   # variasi kecepatan
        fitur.append(np.max(v, axis=1) - np.min(v, axis=1))  # rentang kecepatan
    return np.hstack(fitur)


def eval_rf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    fitur: str = "f1",
    class_weight: str | None = "balanced",
    seed: int = 1,
) -> tuple[float, float, float, int]:
    fn = ekstraksi_fitur_f1 if fitur == "f1" else ekstraksi_fitur_pose
    Xtr_f = fn(X_tr)
    Xva_f = fn(X_va)
    mu = Xtr_f.mean(0)
    sd = Xtr_f.std(0) + 1e-6
    Xtr_s = (Xtr_f - mu) / sd
    Xva_s = (Xva_f - mu) / sd

    rf = RandomForestClassifier(
        n_estimators=200 if fitur == "f1" else 100,
        max_depth=10,
        min_samples_split=2,
        random_state=seed,
        class_weight=class_weight,
    )
    rf.fit(Xtr_s, y_tr)
    pred = rf.predict(Xva_s)

    acc = float(accuracy_score(y_va, pred))
    f1_m = float(f1_score(y_va, pred, average="macro", zero_division=0))
    f1_k = f1_score(y_va, pred, labels=list(range(len(KELAS))), average=None, zero_division=0)
    return acc, f1_m, float(f1_k[ID_MELINTAS]), int(Xtr_f.shape[1])


def main() -> None:
    X0, y0, p0 = muat_data_shift(shift=0)
    X2, y2, p2 = muat_data_shift(shift=2)
    tr0, va0 = np.isin(p0, ["P01", "P02", "P03", "P04"]), p0 == "P05"
    tr2, va2 = np.isin(p2, ["P01", "P02", "P03", "P04"]), p2 == "P05"

    print("=== ABLATION NON-DL (Random Forest, seed=1) ===")
    for nama, (Xs, ys, tr, va) in [("shift=0 (resmi)", (X0, y0, tr0, va0)), ("shift=+2 (k+2)", (X2, y2, tr2, va2))]:
        print(f"\n--- {nama} ---")
        for fitur, cw, label in [
            ("f0", "balanced", "F0 (Sprint 1 +flatten, balanced)"),
            ("f1", "balanced", "F1 (Awal/Akhir+Vel, balanced)   "),
            ("f1", None,       "F1 (Awal/Akhir+Vel, None)       "),
            ("f0", None,       "F0 (Sprint 1 +flatten, None)    "),
        ]:
            acc, f1m, f1mel, dim = eval_rf(Xs[tr], ys[tr], Xs[va], ys[va], fitur=fitur, class_weight=cw, seed=1)
            print(f"{label} | dim={dim:4d} | acc={acc:.4f} | macro_f1={f1m:.4f} | f1_melintas={f1mel:.4f}")


if __name__ == "__main__":
    main()
