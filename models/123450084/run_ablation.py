import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.protokol.data import muat

KONDISI_PER_PARTISIPAN = 18
GESER_KONDISI = 2


class SmallTimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, num_classes=6, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 200, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        T = x.size(1)
        h = self.input_proj(x) + self.pos_emb[:, :T, :]
        h = self.encoder(h)
        h = h.mean(dim=1)
        return self.head(h)

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _data_ablation(X_train, y_train, tanpa_koreksi):
    if len(X_train) != len(y_train):
        raise ValueError("Jumlah sampel fitur dan label latih tidak sama.")
    if len(X_train) % KONDISI_PER_PARTISIPAN != 0:
        raise ValueError(
            "Jumlah sampel latih harus merupakan kelipatan "
            f"{KONDISI_PER_PARTISIPAN} kondisi per partisipan."
        )

    fitur, label = [], []
    for awal in range(0, len(X_train), KONDISI_PER_PARTISIPAN):
        akhir = awal + KONDISI_PER_PARTISIPAN
        fitur.append(X_train[awal + GESER_KONDISI:akhir])
        if tanpa_koreksi:
            label.append(y_train[awal:akhir - GESER_KONDISI])
        else:
            label.append(y_train[awal + GESER_KONDISI:akhir])

    return np.concatenate(fitur), np.concatenate(label)


def run_experiment(tanpa_koreksi=False, fitur_ujung=False, seed=1, sesi_dir="data/sesi_tim09", epochs=25, lr=1e-3, batch_size=16):
    t_mulai = time.time()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sesi_path = Path(sesi_dir)
    if not sesi_path.is_absolute():
        sesi_path = ROOT / sesi_path
    X_train, y_train, X_val, y_val, _, _ = muat(sesi_dir=str(sesi_path))

    X_train, y_train = _data_ablation(X_train, y_train, tanpa_koreksi)

    # Tambahan Ablation 2: Fitur Posisi Ujung (Delta Awal-Akhir Lintasan)
    if fitur_ujung:
        delta_train = X_train[:, -1, :] - X_train[:, 0, :]
        delta_val = X_val[:, -1, :] - X_val[:, 0, :]
        delta_train = np.repeat(np.expand_dims(delta_train, axis=1), X_train.shape[1], axis=1)
        delta_val = np.repeat(np.expand_dims(delta_val, axis=1), X_val.shape[1], axis=1)
        X_train = np.concatenate([X_train, delta_train], axis=-1)
        X_val = np.concatenate([X_val, delta_val], axis=-1)

    input_dim = X_train.shape[-1]
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = SmallTimeSeriesTransformer(input_dim=input_dim, num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_preds = model(torch.tensor(X_val, dtype=torch.float32).to(device)).argmax(dim=1).cpu().numpy()

    f1_val = float(f1_score(y_val, val_preds, average="macro"))
    val_acc = float(accuracy_score(y_val, val_preds))
    # Metrik khusus kelas 'melintas tanpa berhenti' (index 5)
    f1_melintas = float(f1_score(y_val == 5, val_preds == 5, average="binary", zero_division=0))
    durasi = round(time.time() - t_mulai, 1)

    return {
        "val_acc": round(val_acc, 6),
        "val_macro_f1": round(f1_val, 6),
        "f1_melintas": round(f1_melintas, 6),
        "durasi_detik": durasi,
        "sampel_latih": int(len(y_train)),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sesi_dir", type=str, default="data/sesi_tim09")
    args = parser.parse_args()

    print("=== Menjalankan Ablation Study (Koreksi Label & Fitur Lintasan) ===")
    res_A0 = run_experiment(tanpa_koreksi=True, fitur_ujung=False, seed=args.seed, sesi_dir=args.sesi_dir)
    res_A1 = run_experiment(tanpa_koreksi=False, fitur_ujung=False, seed=args.seed, sesi_dir=args.sesi_dir)
    res_M1 = run_experiment(tanpa_koreksi=False, fitur_ujung=True, seed=args.seed, sesi_dir=args.sesi_dir)

    hasil_ablation = {
        "nim": "123450084",
        "model": "Transformer",
        "seed": args.seed,
        "koreksi_label": {
            "geser_kondisi": GESER_KONDISI,
            "kondisi_per_partisipan": KONDISI_PER_PARTISIPAN,
            "sebelum_koreksi": "label kondisi k dipasangkan dengan fitur kondisi k+2; dua kondisi batas per partisipan dibuang tanpa wrap pada kedua mode",
            "label_validasi_diubah": False,
        },
        "ablation_1_koreksi_protokol": {
            "sebelum_koreksi": res_A0,
            "sesudah_koreksi": res_A1
        },
        "ablation_2_melintas_vs_keluar": {
            "fitur_standar": res_A1,
            "fitur_ujung_lintasan": res_M1
        }
    }

    out_dir = ROOT / "results" / "123450084"
    os.makedirs(out_dir, exist_ok=True)
    out_path = out_dir / "ablation_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(hasil_ablation, f, indent=2, ensure_ascii=False)

    print(f"\n[SELESAI] Hasil Ablation disimpan di: {out_path}")
    print(f"Ablation 1 (Label Shift) -> Sebelum F1: {res_A0['val_macro_f1']} | Sesudah F1: {res_A1['val_macro_f1']}")
    print(f"Ablation 2 (Melintas)    -> Fitur Standar F1-Melintas: {res_A1['f1_melintas']} | Fitur Ujung F1-Melintas: {res_M1['f1_melintas']}")

if __name__ == "__main__":
    main()