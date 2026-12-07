import numpy as np
import pandas as pd

lbl = pd.read_csv("data/sesi_tim09/label.csv")
pose = pd.read_csv("data/sesi_tim09/pose.csv").sort_values("t_host")
feat_cols = [c for c in pose.columns if c != "t_host"]

# 1. FPS & frame gagal deteksi
dt = np.diff(pose["t_host"])
nan_frames = pose[feat_cols].isna().all(axis=1).sum()
print("=== 1. INFO POSE & MISSING ===")
print(f"Total frame pose : {len(pose)} | FPS median: {1.0 / np.median(dt):.2f}")
print(f"Frame gagal deteksi (NaN semua): {nan_frames}/{len(pose)} ({nan_frames / len(pose) * 100:.1f}%)")

# 2. Jumlah frame terdeteksi per blok (P01-P06)
print("\n=== 2. CEK BLOK & WAKTU ===")
for b, g in lbl.groupby("blok"):
    p = g["partisipan"].iloc[0]
    t0, t1 = g["t_mulai_host"].min(), g["t_selesai_host"].max()
    sub = pose[(pose["t_host"] >= t0) & (pose["t_host"] <= t1)]
    det = (~sub[feat_cols].isna().all(axis=1)).sum()
    print(f"Blok {b} ({p}): label [{t0:.1f}, {t1:.1f}] | frames={len(sub)}, terdeteksi={det}")

# 3. Uji konsistensi geser klip (k vs k+2)
print("\n=== 3. CEK ARAH & DETEKSI (SHIFT 0 vs +2) ===")
for shift in [0, 2]:
    rows = []
    for _, g in lbl.groupby("blok"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - shift):
            r_lbl = g.iloc[i]
            r_clip = g.iloc[i + shift]
            t0, t1 = r_clip["t_mulai_host"] + 1.0, r_clip["t_selesai_host"]
            seg = pose[(pose["t_host"] >= t0) & (pose["t_host"] <= t1)]
            hx = seg[["x23", "x24"]].mean(axis=1).dropna()
            det_rate = len(hx) / max(len(seg), 1)
            x0 = hx.iloc[0] if len(hx) >= 1 else np.nan
            x1 = hx.iloc[-1] if len(hx) >= 1 else np.nan
            dx = (x1 - x0) if len(hx) >= 2 else np.nan
            rows.append((r_lbl["lintasan"], det_rate, x0, x1, dx))

    df_s = pd.DataFrame(rows, columns=["lintasan", "det", "x0", "x1", "dx"])
    print(f"\n-- Shift +{shift} kondisi --")
    print(
        df_s.groupby("lintasan")
        .agg(n=("x0", "count"), det=("det", "mean"), x0=("x0", "mean"), x1=("x1", "mean"), dx=("dx", "mean"))
        .round(3)
    )