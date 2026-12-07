from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SESI_DIR = ROOT / "data" / "sesi_tim09"
sys.path.insert(0, str(ROOT))
from src.protokol.data import muat


@pytest.fixture(scope="module")
def session_data():
    if not SESI_DIR.exists():
        pytest.skip(f"Folder {SESI_DIR} tidak ditemukan.")
    return muat(sesi_dir=str(SESI_DIR))


def test_no_data_leakage(session_data):
    """Memastikan tidak ada satuan data yang tumpang tindih antara train, val, dan test."""
    X_train, y_train, X_val, y_val, X_test, y_test = session_data

    train_windows = {x.tobytes() for x in X_train}
    val_windows = {x.tobytes() for x in X_val}
    test_windows = {x.tobytes() for x in X_test}

    train_val_overlap = train_windows.intersection(val_windows)
    train_test_overlap = train_windows.intersection(test_windows)
    val_test_overlap = val_windows.intersection(test_windows)

    assert len(train_val_overlap) == 0, f"Ada {len(train_val_overlap)} sample bocor antara Train dan Val!"
    assert len(train_test_overlap) == 0, f"Ada {len(train_test_overlap)} sample bocor antara Train dan Test!"
    assert len(val_test_overlap) == 0, f"Ada {len(val_test_overlap)} sample bocor antara Val dan Test!"

    label_path = SESI_DIR / "label.csv"
    pose_path = SESI_DIR / "pose.csv"
    if not label_path.exists() or not pose_path.exists():
        pytest.skip("label.csv dan pose.csv diperlukan untuk memeriksa pemisahan partisipan.")

    labels = pd.read_csv(label_path)
    timestamps = np.sort(pd.read_csv(pose_path, usecols=["t_host"])["t_host"].to_numpy())
    classes = sorted(labels["lintasan"].astype(str).unique())
    label_to_id = {label: index for index, label in enumerate(classes)}

    rows = []
    for row in labels.itertuples(index=False):
        mulai = float(row.t_mulai_host) + 1.0
        selesai = float(row.t_selesai_host)
        awal = np.searchsorted(timestamps, mulai, side="left")
        akhir = np.searchsorted(timestamps, selesai, side="right")
        if akhir - awal >= 2:
            rows.append((str(row.partisipan), label_to_id[str(row.lintasan)]))

    participants = np.array([participant for participant, _ in rows])
    expected_labels = np.array([label for _, label in rows])
    val_mask = participants == "P05"
    test_mask = participants == "P06"
    train_mask = ~(val_mask | test_mask)

    assert np.array_equal(y_train, expected_labels[train_mask])
    assert np.array_equal(y_val, expected_labels[val_mask])
    assert np.array_equal(y_test, expected_labels[test_mask])
    train_parts = set(participants[train_mask])
    val_parts = set(participants[val_mask])
    test_parts = set(participants[test_mask])
    assert train_parts.isdisjoint(val_parts)
    assert train_parts.isdisjoint(test_parts)
    assert val_parts.isdisjoint(test_parts)


def test_label_range(session_data):
    """Memastikan label berada dalam rentang kelas yang valid (0-5)."""
    _, y_train, _, y_val, _, y_test = session_data
    all_y = np.concatenate([y_train, y_val, y_test])

    assert np.all(all_y >= 0) and np.all(all_y <= 5), "Terdapat label di luar jangkauan 0-5!"