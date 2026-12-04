"""Cached speech clip dataset."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "audio_mels"


class CachedSpeechDataset(Dataset):
    def __init__(self, split: str):
        blob = torch.load(CACHE / f"{split}.pt", weights_only=False)
        self.xs = blob["x"]
        self.ys = blob["y"]

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, idx):
        return torch.from_numpy(self.xs[idx]), int(self.ys[idx])
