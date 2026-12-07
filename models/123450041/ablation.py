import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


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


def _resample(arr: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    if len(arr) == target_len:
        return arr.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, len(arr))
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.stack([np.interp(x_new, x_old, arr[:, j]) for j in range(arr.shape[1])], axis=1).astype(np.float32)


def muat_data_lokal(shift: int = 0):
    lbl = pd.read_csv("data/sesi_tim09/label.csv")
    pose = pd.read_csv("data/sesi_tim09/pose.csv").sort_values("t_host")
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


def tambah_fitur_m1(X: np.ndarray) -> np.ndarray:
    """M1: tambah posisi awal, posisi akhir, dan perpindahan neto (akhir - awal) sepanjang waktu."""
    T = X.shape[1]
    awal = np.repeat(X[:, :1, :], T, axis=1)
    akhir = np.repeat(X[:, -1:, :], T, axis=1)
    delta = np.repeat(X[:, -1:, :] - X[:, :1, :], T, axis=1)
    return np.concatenate([X, awal, akhir, delta], axis=2).astype(np.float32)


def buat_cnn(n_fitur: int, dropout: float = 0.2) -> nn.Module:
    layers = [
        nn.Conv1d(n_fitur, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2),
        nn.Conv1d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
    ]
    if dropout > 0:
        layers.append(nn.Dropout(p=dropout))
    layers.append(nn.Linear(64, len(KELAS)))
    return nn.Sequential(*layers)


def latih_evaluasi(X_tr, y_tr, X_va, y_va, seed: int, fitur: str, dropout: float, weight_decay: float):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Normalisasi hanya dari data latih
    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr_n = (X_tr - mean) / std
    X_va_n = (X_va - mean) / std

    if fitur == "m1":
        X_tr_n = tambah_fitur_m1(X_tr_n)
        X_va_n = tambah_fitur_m1(X_va_n)

    Xtr_t = torch.tensor(X_tr_n, dtype=torch.float32).permute(0, 2, 1).contiguous()
    Xva_t = torch.tensor(X_va_n, dtype=torch.float32).permute(0, 2, 1).contiguous()
    ytr_t = torch.tensor(y_tr, dtype=torch.long)

    model = buat_cnn(Xtr_t.shape[1], dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=16, shuffle=True)

    model.train()
    for _ in range(20):
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xva_t).argmax(dim=1).numpy()

    acc = accuracy_score(y_va, pred)
    f1_macro = f1_score(y_va, pred, average="macro", zero_division=0)
    f1_per_kelas = f1_score(y_va, pred, labels=list(range(len(KELAS))), average=None, zero_division=0)
    f1_melintas = float(f1_per_kelas[ID_MELINTAS])
    return acc, f1_macro, f1_melintas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    print("=== ABLATION 1: Koreksi Label (A0: shift=0 vs A1: shift=+2) | Fitur M0 + Reg Ringan ===")
    for nama, sh in [("A0 (label k)", 0), ("A1 (label k+2)", 2)]:
        X, y, parts = muat_data_lokal(shift=sh)
        m_val = parts == "P05"
        m_tr = ~(m_val | (parts == "P06"))
        acc, f1, f1_mel = latih_evaluasi(X[m_tr], y[m_tr], X[m_val], y[m_val], args.seed, "m0", 0.2, 1e-4)
        print(f"  {nama:16s} | n_tr={m_tr.sum()} n_va={m_val.sum()} | val_acc={acc:.4f} | val_macro_f1={f1:.4f} | f1_melintas={f1_mel:.4f}")

    print("\n=== ABLATION 2: Fitur Awal/Akhir (M0 vs M1) + Regularisasi Ringan (pada shift=+2 & shift=0) ===")
    for sh in [0, 2]:
        X, y, parts = muat_data_lokal(shift=sh)
        m_val = parts == "P05"
        m_tr = ~(m_val | (parts == "P06"))
        for nama, fit, dr, wd in [
            ("M0 (tanpa reg)", "m0", 0.0, 0.0),
            ("M0 (+reg ringan)", "m0", 0.2, 1e-4),
            ("M1 (+awal/akhir, +reg)", "m1", 0.2, 1e-4),
        ]:
            acc, f1, f1_mel = latih_evaluasi(X[m_tr], y[m_tr], X[m_val], y[m_val], args.seed, fit, dr, wd)
            print(f"  shift=+{sh} | {nama:24s} | val_acc={acc:.4f} | val_macro_f1={f1:.4f} | f1_melintas={f1_mel:.4f}")

    print("\n=== VALIDASI SILANG 6-FOLD PER PARTISIPAN (M1 + reg ringan) ===")
    for sh in [0, 2]:
        X, y, parts = muat_data_lokal(shift=sh)
        f1s = []
        for p in sorted(np.unique(parts)):
            m_va = parts == p
            m_tr = ~m_va
            acc, f1, _ = latih_evaluasi(X[m_tr], y[m_tr], X[m_va], y[m_va], args.seed, "m1", 0.2, 1e-4)
            f1s.append(f1)
            print(f"  shift=+{sh} | val={p} | val_acc={acc:.4f} | val_macro_f1={f1:.4f}")
        print(f"  -> shift=+{sh} Rerata 6-Fold F1-makro: {np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f}")


if __name__ == "__main__":
    main()