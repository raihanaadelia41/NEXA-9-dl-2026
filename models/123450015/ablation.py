"""Skrip Ablation & Audit Mutu Jalur Transfer Learning (123450015 - ResNet-18).

Menjalankan:
1. Audit rasio gagal deteksi pose per frame pada pose.csv.
2. Ablation 1 (Utama): A0 (label k) vs A1 (koreksi label k+2), 1 seed.
3. Ablation 2 (Utama): M0 (citra 3x repeat Sprint 1) vs M1 (3-channel: posisi,
   kecepatan dX, perpindahan awal-akhir + Dropout), lapor F1 kelas melintas.
4. Validasi silang 6-fold per partisipan (P01-P06) pada k vs k+2.

Jalankan:
    python models/123450015/ablation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv
from sklearn.metrics import accuracy_score, f1_score

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

SEQ_LEN = 70
KELAS = [
    "berhenti di meja",
    "keluar ke kanan",
    "keluar ke kiri",
    "masuk dari kanan",
    "masuk dari kiri",
    "melintas tanpa berhenti",
]
LABEL_TO_ID = {k: i for i, k in enumerate(KELAS)}
ID_MELINTAS = LABEL_TO_ID["melintas tanpa berhenti"]
PARTISIPAN = ["P01", "P02", "P03", "P04", "P05", "P06"]


def audit_pose_gagal() -> tuple[int, int, float]:
    """Hitung rasio frame gagal deteksi pose (seluruh koordinat 0/NaN) pada pose.csv."""
    pose = pd.read_csv(AKAR / "data/sesi_tim09/pose.csv")
    fitur_cols = [c for c in pose.select_dtypes(include=[np.number]).columns if c != "t_host"]
    vals = pose[fitur_cols].fillna(0.0).to_numpy()
    gagal = int((np.abs(vals).sum(axis=1) == 0.0).sum())
    total = int(len(vals))
    return gagal, total, gagal / total if total else 0.0


def _resample(arr: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    if len(arr) == target_len:
        return arr.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, len(arr))
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.stack([np.interp(x_new, x_old, arr[:, j]) for j in range(arr.shape[1])], axis=1).astype(np.float32)


def muat_data_shift(shift: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Muat pose.csv + label.csv dengan pergeseran klip terhadap label sebesar `shift`."""
    lbl = pd.read_csv(AKAR / "data/sesi_tim09/label.csv")
    pose = pd.read_csv(AKAR / "data/sesi_tim09/pose.csv").sort_values("t_host")
    fitur_cols = [c for c in pose.select_dtypes(include=[np.number]).columns if c != "t_host"]
    pose[fitur_cols] = pose[fitur_cols].fillna(0.0)

    X_list, y_list, p_list = [], [], []
    for _, g in lbl.groupby("blok"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - shift):
            r_lbl = g.iloc[i]
            r_clip = g.iloc[i + shift]
            t0 = float(r_clip["t_mulai_host"]) + 1.0
            t1 = float(r_clip["t_selesai_host"])
            seg = pose[(pose["t_host"] >= t0) & (pose["t_host"] <= t1)][fitur_cols].to_numpy()
            if len(seg) < 2:
                continue
            X_list.append(_resample(seg))
            y_list.append(LABEL_TO_ID[str(r_lbl["lintasan"])])
            p_list.append(str(r_lbl["partisipan"]))

    return np.stack(X_list), np.array(y_list, dtype=np.int64), np.array(p_list)


def _ke_citra_m0(X: np.ndarray, ukuran: int = 64) -> torch.Tensor:
    """M0 (Sprint 1): min-max per sampel lalu diulang 3x ke RGB."""
    arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
    mn = arr.min(axis=(1, 2), keepdims=True)
    mx = arr.max(axis=(1, 2), keepdims=True)
    arr = np.where(mx > mn, (arr - mn) / (mx - mn + 1e-8), arr)
    t = torch.tensor(arr).unsqueeze(1)
    t = F.interpolate(t, size=(ukuran, ukuran), mode="bilinear", align_corners=False)
    return t.repeat(1, 3, 1, 1)


def _ke_citra_m1(X: np.ndarray, ukuran: int = 64) -> torch.Tensor:
    """M1 (Sprint 2): 3 channel gerak [posisi, kecepatan dX, perpindahan dari awal X-X0]."""
    arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
    # Channel 0: posisi ternormalisasi z-score (sudah dari train)
    pos = np.clip(arr / 3.0, -1.0, 1.0) * 0.5 + 0.5
    # Channel 1: kecepatan/arah antar-frame (dX)
    vel = np.zeros_like(arr)
    vel[:, 1:, :] = arr[:, 1:, :] - arr[:, :-1, :]
    vel = np.tanh(vel * 2.0) * 0.5 + 0.5
    # Channel 2: perpindahan neto dari frame awal jendela (membedakan melintas vs keluar)
    disp = arr - arr[:, :1, :]
    disp = np.tanh(disp) * 0.5 + 0.5

    gabung = np.stack([pos, vel, disp], axis=1)  # (N, 3, T, F)
    t = torch.tensor(gabung, dtype=torch.float32)
    return F.interpolate(t, size=(ukuran, ukuran), mode="bilinear", align_corners=False)


def _bangun_resnet18(jumlah_kelas: int, dropout: float = 0.0) -> nn.Module:
    model = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.fc.in_features
    if dropout > 0.0:
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, jumlah_kelas))
    else:
        model.fc = nn.Linear(in_features, jumlah_kelas)
    return model


def latih_evaluasi(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = 1,
    mode: str = "m1",
    dropout: float = 0.3,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-3,
) -> tuple[float, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-8
    X_tr_n = (X_tr - mean) / std
    X_va_n = (X_va - mean) / std

    fn_citra = _ke_citra_m1 if mode == "m1" else _ke_citra_m0
    Xtr_t = fn_citra(X_tr_n).to(device)
    Xva_t = fn_citra(X_va_n).to(device)
    ytr_t = torch.tensor(y_tr, dtype=torch.long).to(device)

    model = _bangun_resnet18(len(KELAS), dropout=dropout).to(device)
    opt = torch.optim.Adam(model.fc.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=8, gamma=0.5)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr_t), device=device)
        for i in range(0, len(Xtr_t), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xva_t).argmax(dim=1).cpu().numpy()

    acc = float(accuracy_score(y_va, pred))
    f1_macro = float(f1_score(y_va, pred, average="macro", zero_division=0))
    f1_kelas = f1_score(y_va, pred, labels=list(range(len(KELAS))), average=None, zero_division=0)
    f1_melintas = float(f1_kelas[ID_MELINTAS])
    return acc, f1_macro, f1_melintas


def main() -> None:
    gagal, total, rasio = audit_pose_gagal()
    print(f"[AUDIT POSE] Gagal deteksi: {gagal}/{total} frame ({rasio * 100:.2f}%)")

    X0, y0, p0 = muat_data_shift(shift=0)
    X2, y2, p2 = muat_data_shift(shift=2)

    # Split tetap P05
    tr0 = np.isin(p0, ["P01", "P02", "P03", "P04"])
    va0 = p0 == "P05"
    tr2 = np.isin(p2, ["P01", "P02", "P03", "P04"])
    va2 = p2 == "P05"

    print("\n=== ABLATION 1 (Utama): Sebelum vs Sesudah Koreksi Label (k vs k+2) [M1, seed=1] ===")
    a0_acc, a0_f1, a0_mel = latih_evaluasi(X0[tr0], y0[tr0], X0[va0], y0[va0], seed=1, mode="m1", dropout=0.3)
    a1_acc, a1_f1, a1_mel = latih_evaluasi(X2[tr2], y2[tr2], X2[va2], y2[va2], seed=1, mode="m1", dropout=0.3)
    print(f"A0 (shift=0, k  ) | n_tr={tr0.sum()} n_va={va0.sum()} | acc={a0_acc:.4f} | macro_f1={a0_f1:.4f} | f1_melintas={a0_mel:.4f}")
    print(f"A1 (shift=2, k+2) | n_tr={tr2.sum()} n_va={va2.sum()} | acc={a1_acc:.4f} | macro_f1={a1_f1:.4f} | f1_melintas={a1_mel:.4f}")

    print("\n=== ABLATION 2 (Utama): M0 (Sprint 1) vs M1 (Gerak+Awal/Akhir) [shift=+2, seed=1] ===")
    m0_acc, m0_f1, m0_mel = latih_evaluasi(X2[tr2], y2[tr2], X2[va2], y2[va2], seed=1, mode="m0", dropout=0.0, epochs=20, batch_size=32)
    print(f"M0 (Sprint 1 3x-repeat)       | acc={m0_acc:.4f} | macro_f1={m0_f1:.4f} | f1_melintas={m0_mel:.4f}")
    print(f"M1 (3-ch posisi+vel+disp+reg) | acc={a1_acc:.4f} | macro_f1={a1_f1:.4f} | f1_melintas={a1_mel:.4f}")

    print("\n=== ABLATION 2b (Kondisi Evaluator Resmi shift=0): M0 vs M1 [seed=1] ===")
    m0_s0_acc, m0_s0_f1, m0_s0_mel = latih_evaluasi(X0[tr0], y0[tr0], X0[va0], y0[va0], seed=1, mode="m0", dropout=0.0, epochs=20, batch_size=32)
    print(f"M0 (shift=0) | acc={m0_s0_acc:.4f} | macro_f1={m0_s0_f1:.4f} | f1_melintas={m0_s0_mel:.4f}")
    print(f"M1 (shift=0) | acc={a0_acc:.4f} | macro_f1={a0_f1:.4f} | f1_melintas={a0_mel:.4f}")

    print("\n=== TAMBAHAN: Validasi Silang 6-Fold per Partisipan (M1, seed=1) ===")
    for nama_shift, (Xs, ys, ps) in [("shift=0 (k)", (X0, y0, p0)), ("shift=+2 (k+2)", (X2, y2, p2))]:
        f1s = []
        detail = []
        for val_p in PARTISIPAN:
            m_va = ps == val_p
            m_tr = ~m_va
            _, f1_fold, _ = latih_evaluasi(Xs[m_tr], ys[m_tr], Xs[m_va], ys[m_va], seed=1, mode="m1", dropout=0.3)
            f1s.append(f1_fold)
            detail.append(f"{val_p}:{f1_fold:.4f}")
        print(f"{nama_shift:14s} | " + " ".join(detail) + f" | mean±std={np.mean(f1s):.4f}±{np.std(f1s):.4f}")


if __name__ == "__main__":
    main()
