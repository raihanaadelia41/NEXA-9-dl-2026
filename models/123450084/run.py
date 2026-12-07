import os
import sys
import json
import subprocess
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Tambahkan root repo ke sys.path agar src.protokol.data bisa diimpor
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.protokol.data import muat


class SmallTimeSeriesTransformer(nn.Module):
    """Encoder Transformer kecil untuk urutan (pose + PIR + sensor pintu)."""
    def __init__(self, input_dim, num_classes=6, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 200, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: (B, T, F)
        T = x.size(1)
        h = self.input_proj(x) + self.pos_emb[:, :T, :]
        h = self.encoder(h)
        h = h.mean(dim=1)  # Global average pooling sepanjang waktu
        return self.head(h)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def jalankan_single_seed(seed, final, args, device, X_train, y_train, X_val, X_test, akar, nim, out_dir):
    t_mulai = time.time()
    set_seed(seed)

    input_dim = X_train.shape[-1]
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model = SmallTimeSeriesTransformer(input_dim=input_dim, num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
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
        test_preds = (
            model(torch.tensor(X_test, dtype=torch.float32).to(device)).argmax(dim=1).cpu().numpy()
            if final and X_test is not None
            else None
        )
    if args.simulasi:
        print("=== PEMERIKSAAN KELUARAN ===")
        print(f"val_preds: {val_preds.shape} {val_preds.dtype}")

        assert val_preds.shape == (18,), f"Bentuk harus (18,), dapat {val_preds.shape}"
        assert np.issubdtype(val_preds.dtype, np.integer), f"Dtype harus integer, dapat {val_preds.dtype}"
        assert np.all((val_preds >= 0) & (val_preds < 6)), "Nilai prediksi di luar rentang [0, 5]"

        print("PASS: bentuk dan rentang prediksi simulasi valid.")
        print("Bentuk masukan model : (batch, 70, 34)")
        print("Bentuk keluaran model: (batch, 6)")
        print("[SIMULASI] Evaluator dilewati; metrics.json tidak ditulis.")
        return

    durasi_detik = round(time.time() - t_mulai, 1)
    perangkat = args.perangkat or ("cuda" if torch.cuda.is_available() else "cpu laptop")

    pred_val_path = os.path.join(out_dir, "pred_val.npy")
    np.save(pred_val_path, np.asarray(val_preds))

    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", nim,
        "--model", "trf",
        "--seed", str(seed),
        "--pred-val", pred_val_path,
        "--durasi", f"{durasi_detik:.1f}",
        "--perangkat", perangkat,
    ]
    if test_preds is not None:
        pred_test_path = os.path.join(out_dir, "pred_test.npy")
        np.save(pred_test_path, np.asarray(test_preds))
        perintah += ["--pred-test", pred_test_path]

    subprocess.run(perintah, check=True, cwd=akar)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None, help="jika diisi, hanya jalankan seed tersebut")
    parser.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    parser.add_argument("--sesi_dir", type=str, default="data/sesi_tim09")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--perangkat", type=str, default=None)
    parser.add_argument(
        "--simulasi",
        action="store_true",
        help="Uji kerangka menggunakan data simulasi; tidak menulis metrics.json.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    akar = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    nim = "123450084"
    out_dir = os.path.join(akar, "results", nim)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Muat data sekali
    if args.simulasi:
        sesi_dir = "data/__paksa_mode_simulasi__"
        print("[SIMULASI] Menggunakan data simulasi.")
    else:
        sesi_dir = args.sesi_dir
        if not os.path.isabs(sesi_dir):
            sesi_dir = os.path.join(akar, sesi_dir)
    X_train, y_train, X_val, _, X_test, _ = muat(sesi_dir=sesi_dir)

    # 2. Tentukan daftar seed (jika --seed spesifik tidak diberikan, jalankan 3 seed untuk DoD Sprint 2)
    daftar_seed = [args.seed] if args.seed is not None else [1, 2, 3]
    hasil_seed = []

    print(f"=== Menjalankan Transformer pada seed: {daftar_seed} ===")
    for s in daftar_seed:
        print(f"\n--- Running Seed {s} ---")
        final_seed = args.final and s == daftar_seed[-1]
        jalankan_single_seed(s, final_seed, args, device, X_train, y_train, X_val, X_test, akar, nim, out_dir)
        if not args.simulasi:
            with open(os.path.join(out_dir, "metrics.json"), encoding="utf-8") as f:
                hasil_seed.append(json.load(f))

    if args.simulasi:
        return

    print(f"\n[SELESAI] Eksekusi {len(daftar_seed)} seed selesai dan metrics.json terbarui.")
    if args.seed is None:
        nama_metrik = set.intersection(*(set(hasil["metrik"]) for hasil in hasil_seed))
        ringkasan = {
            nama: {
                "mean": float(np.mean([hasil["metrik"][nama] for hasil in hasil_seed])),
                "std": float(np.std([hasil["metrik"][nama] for hasil in hasil_seed])),
            }
            for nama in sorted(nama_metrik)
        }
        path_ringkasan = os.path.join(out_dir, "metrics_seeds.json")
        with open(path_ringkasan, "w", encoding="utf-8") as f:
            json.dump({"runs": hasil_seed, "ringkasan": ringkasan}, f, indent=2, ensure_ascii=False)
        print(f"Ringkasan tiga seed disimpan di: {path_ringkasan}")


if __name__ == "__main__":
    main()