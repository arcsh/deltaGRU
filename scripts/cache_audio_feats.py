#!/usr/bin/env python3
"""Precompute log-mel features for Speech Commands clips."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audio import (
    KEYWORDS,
    find_sc_root,
    list_wavs,
    load_background,
    load_wav,
    log_mel,
    which_set,
    SR,
)
from src.utils import CACHE, seed_all


def main():
    seed_all(42)
    root = find_sc_root()
    out = CACHE / "audio_mels"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "testing"):
        items = list_wavs(root, split)
        # subsample unknown for train cache size
        kw = [it for it in items if it[1] < 10]
        unk = [it for it in items if it[1] == 10]
        if split == "train" and len(unk) > 1500:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(unk), 1500, replace=False)
            unk = [unk[i] for i in idx]
        elif split != "train" and len(unk) > 400:
            rng = np.random.RandomState(43)
            idx = rng.choice(len(unk), 400, replace=False)
            unk = [unk[i] for i in idx]
        items = kw + unk
        xs, ys = [], []
        for path, lab in tqdm(items, desc=split):
            feat = log_mel(load_wav(path))
            xs.append(feat)
            ys.append(lab)
        # silence samples from bg
        bg = load_background(root)
        n_sil = 400 if split == "train" else 100
        rng = np.random.RandomState(100 + hash(split) % 50)
        for i in range(n_sil):
            if bg:
                b = bg[rng.randint(0, len(bg))]
                if len(b) > SR:
                    s = rng.randint(0, len(b) - SR)
                    audio = b[s : s + SR] * rng.uniform(0.0, 0.3)
                else:
                    audio = np.zeros(SR, np.float32)
            else:
                audio = np.zeros(SR, np.float32)
            xs.append(log_mel(audio))
            ys.append(11)
        torch.save({"x": xs, "y": ys}, out / f"{split}.pt")
        print(split, len(xs))
    print("DONE")


if __name__ == "__main__":
    main()
