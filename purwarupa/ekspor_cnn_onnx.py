"""Ekspor model CNN 1D terpilih (123450041) ke ONNX untuk Purwarupa B-min (#26).

Melatih CNN 1D (32 -> 64, kernel=3, Dropout=0.2, Adam wd=1e-4) pada data latih
P01-P04 dengan koreksi label k+2 (shift=2) agar sinkron untuk contoh inferensi
validasi P05, lalu mengekspor ke `purwarupa/cnn1d.onnx` dan `purwarupa/norm_stats.npz`.

Jalankan:
    python purwarupa/ekspor_cnn_onnx.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(AKAR / "models" / "123450015"))

from ablation import KELAS, muat_data_shift  # noqa: E402


def buat_cnn1d(n_fitur: int, n_kelas: int = len(KELAS), dropout: float = 0.2) -> nn.Module:
    """Arsitektur CNN 1D B-min (123450041): Conv1d(32) -> MaxPool -> Conv1d(64) -> AvgPool -> Dropout -> Linear."""
    return nn.Sequential(
        nn.Conv1d(n_fitur, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2),
        nn.Conv1d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(p=dropout),
        nn.Linear(64, n_kelas),
    )


def main() -> None:
    seed = 1
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Muat data primer dengan koreksi k+2 (shift=2) agar label klip sinkron
    X_all, y_all, p_all = muat_data_shift(shift=2)
    m_tr = np.isin(p_all, ["P01", "P02", "P03", "P04"])
    X_tr, y_tr = X_all[m_tr], y_all[m_tr]

    mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    X_tr_n = (X_tr - mean) / std

    Xtr_t = torch.tensor(X_tr_n, dtype=torch.float32).permute(0, 2, 1).contiguous()
    ytr_t = torch.tensor(y_tr, dtype=torch.long)

    model = buat_cnn1d(n_fitur=Xtr_t.shape[1], n_kelas=len(KELAS), dropout=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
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
    out_dir = AKAR / "purwarupa"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "cnn1d.onnx"
    stats_path = out_dir / "norm_stats.npz"

    dummy = torch.randn(1, Xtr_t.shape[1], Xtr_t.shape[2], dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    np.savez(stats_path, mean=mean, std=std)

    kb_onnx = onnx_path.stat().st_size / 1024.0
    kb_stats = stats_path.stat().st_size / 1024.0
    print(f"[OK] Ekspor ONNX selesai: {onnx_path.relative_to(AKAR)} ({kb_onnx:.2f} KB)")
    print(f"[OK] Statistik normalisasi: {stats_path.relative_to(AKAR)} ({kb_stats:.2f} KB)")


if __name__ == "__main__":
    main()
