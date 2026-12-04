"""UCI HAR raw continuous streams (acc+gyro @ 50 Hz)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW_CANDIDATES = [
    ROOT / "data" / "raw" / "HAPT",
    ROOT / "data" / "raw" / "UCI_HAR",
]

# Official subject split (UCI HAR / HAPT same subjects)
TRAIN_SUBJECTS = {1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30}
TEST_SUBJECTS = {2, 4, 9, 10, 12, 13, 18, 20, 24}

ACTIVITY = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}


def find_rawdata() -> Path:
    for root in RAW_CANDIDATES:
        if not root.exists():
            continue
        for p in root.rglob("labels.txt"):
            if list(p.parent.glob("acc_exp*.txt")):
                return p.parent
        direct = root / "RawData"
        if (direct / "labels.txt").exists():
            return direct
    raise FileNotFoundError("RawData not found under data/raw/{HAPT,UCI_HAR}")


def load_experiment(raw: Path, exp: int, user: int) -> Tuple[np.ndarray, np.ndarray]:
    acc_f = raw / f"acc_exp{exp:02d}_user{user:02d}.txt"
    gyro_f = raw / f"gyro_exp{exp:02d}_user{user:02d}.txt"
    acc = np.loadtxt(acc_f)
    gyro = np.loadtxt(gyro_f)
    n = min(len(acc), len(gyro))
    x = np.concatenate([acc[:n], gyro[:n]], axis=1).astype(np.float32)
    return x, np.zeros(n, dtype=np.int64)


def load_all_streams(split: str = "train") -> List[dict]:
    raw = find_rawdata()
    labels = np.loadtxt(raw / "labels.txt", dtype=int)
    # columns: exp_id, user_id, activity_id, start, end (1-indexed)
    subjects = TRAIN_SUBJECTS if split == "train" else TEST_SUBJECTS
    if split == "val":
        # carve val from train subjects
        subjects = {1, 3, 5, 6, 7}
        train_rest = TRAIN_SUBJECTS - subjects
        _ = train_rest  # unused here; caller picks val subjects
    streams = []
    # Group by (exp, user)
    pairs = {}
    for row in labels:
        exp, user, act, start, end = row
        if user not in subjects:
            continue
        pairs.setdefault((exp, user), []).append((act, start - 1, end))  # end inclusive 1-idx → slice end
    for (exp, user), segs in sorted(pairs.items()):
        try:
            x, _ = load_experiment(raw, int(exp), int(user))
        except FileNotFoundError:
            continue
        y = np.zeros(len(x), dtype=np.int64)  # 0 = unlabeled/transition
        for act, s, e in segs:
            if int(act) > 6:
                continue  # HAPT postural transitions — skip
            e = min(int(e), len(x))  # end inclusive (1-indexed in file → already -1 on start)
            y[s:e] = int(act)
        # causal per-channel z-score using running stats (tiny causal norm)
        mean = np.zeros(6, dtype=np.float64)
        m2 = np.zeros(6, dtype=np.float64)
        n = 0
        xn = np.empty_like(x)
        for t in range(len(x)):
            n += 1
            delta = x[t] - mean
            mean += delta / n
            m2 += delta * (x[t] - mean)
            var = m2 / n if n > 1 else np.ones(6)
            xn[t] = (x[t] - mean) / (np.sqrt(var) + 1e-6)
        streams.append(
            {
                "x": xn.astype(np.float32),
                "y": y,
                "exp": int(exp),
                "user": int(user),
                "split": split,
            }
        )
    return streams


class IMUWindowDataset(Dataset):
    """Sliding windows for training; label = mode of labeled frames in window."""

    def __init__(self, streams: List[dict], win=128, hop=64, labeled_only=True):
        self.samples = []
        for si, st in enumerate(streams):
            x, y = st["x"], st["y"]
            for start in range(0, len(x) - win + 1, hop):
                yw = y[start : start + win]
                if labeled_only and (yw == 0).all():
                    continue
                # majority of nonzero labels
                nz = yw[yw > 0]
                if len(nz) == 0:
                    continue
                lab = int(np.bincount(nz).argmax())
                self.samples.append((si, start, win, lab))
        self.streams = streams
        self.win = win

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        si, start, win, lab = self.samples[idx]
        x = self.streams[si]["x"][start : start + win]
        return torch.from_numpy(x), lab - 1  # 0..5 classes
