#!/usr/bin/env python3
"""Phase 1: train dense GRU baselines for IMU and audio."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audio import N_CLASSES as AUDIO_CLASSES
from src.data_audio_cached import CachedSpeechDataset
from src.data_imu import IMUWindowDataset, load_all_streams
from src.models import GRUClassifier
from src.utils import CKPT, CACHE, log_run, save_json, seed_all


def collate_pad(batch):
    xs, ys = zip(*batch)
    # pad to max T in batch
    T = max(x.shape[0] for x in xs)
    I = xs[0].shape[1]
    out = torch.zeros(len(xs), T, I)
    for i, x in enumerate(xs):
        out[i, : x.shape[0]] = x
    return out, torch.tensor(ys, dtype=torch.long)


def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(-1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / max(total, 1)


def train_one(
    name: str,
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    device,
    epochs: int,
    lr: float,
):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    best_val = -1
    best_state = None
    history = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        total_loss = 0
        n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * y.size(0)
            n += y.size(0)
        val_acc = accuracy(model, val_loader, device)
        tr_acc = accuracy(model, train_loader, device) if ep == epochs - 1 else None
        history.append({"epoch": ep, "loss": total_loss / max(n, 1), "val_acc": val_acc})
        print(f"{name} ep{ep}: loss={total_loss/max(n,1):.4f} val={val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_acc = accuracy(model, test_loader, device)
    elapsed = time.time() - t0
    ckpt_path = CKPT / f"{name}.pt"
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "test_acc": test_acc, "val_acc": best_val, "history": history}, ckpt_path)
    rec = {
        "phase": 1,
        "name": name,
        "test_acc": test_acc,
        "val_acc": best_val,
        "epochs": epochs,
        "elapsed_s": elapsed,
        "ckpt": str(ckpt_path),
    }
    log_run(rec)
    save_json(ROOT / "results" / f"{name}.json", rec)
    print(f"{name} TEST={test_acc:.4f} VAL={best_val:.4f}")
    return rec


def make_imu_loaders(batch=64, win=128):
    cache = CACHE / "imu_streams.pt"
    CACHE.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        blob = torch.load(cache, weights_only=False)
        train_s, val_s, test_s = blob["train"], blob["val"], blob["test"]
    else:
        # val subjects carved from official train
        all_train = load_all_streams("train")
        val_users = {1, 3, 5}
        train_s = [s for s in all_train if s["user"] not in val_users]
        val_s = [s for s in all_train if s["user"] in val_users]
        test_s = load_all_streams("test")
        # numpy in streams — save via torch
        torch.save({"train": train_s, "val": val_s, "test": test_s}, cache)
        print(f"cached IMU streams: train={len(train_s)} val={len(val_s)} test={len(test_s)}")
    train_ds = IMUWindowDataset(train_s, win=win, hop=64)
    val_ds = IMUWindowDataset(val_s, win=win, hop=64)
    test_ds = IMUWindowDataset(test_s, win=win, hop=64)
    print(f"IMU windows: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    return (
        DataLoader(train_ds, batch_size=batch, shuffle=True, collate_fn=collate_pad),
        DataLoader(val_ds, batch_size=batch, shuffle=False, collate_fn=collate_pad),
        DataLoader(test_ds, batch_size=batch, shuffle=False, collate_fn=collate_pad),
    )


def make_audio_loaders(batch=64):
    train_ds = CachedSpeechDataset("train")
    val_ds = CachedSpeechDataset("validation")
    test_ds = CachedSpeechDataset("testing")
    print(f"Audio clips: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    return (
        DataLoader(train_ds, batch_size=batch, shuffle=True, collate_fn=collate_pad, num_workers=0),
        DataLoader(val_ds, batch_size=batch, shuffle=False, collate_fn=collate_pad, num_workers=0),
        DataLoader(test_ds, batch_size=batch, shuffle=False, collate_fn=collate_pad, num_workers=0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["imu", "audio", "both"], default="both")
    ap.add_argument("--epochs-imu", type=int, default=8)
    ap.add_argument("--epochs-audio", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    seed_all(42)
    device = torch.device(args.device)

    results = {}
    if args.task in ("imu", "both"):
        tr, va, te = make_imu_loaders()
        for H in (64, 128):
            model = GRUClassifier(6, H, 6).to(device)
            results[f"imu_h{H}"] = train_one(
                f"imu_dense_h{H}", model, tr, va, te, device, args.epochs_imu, 1e-3
            )
    if args.task in ("audio", "both"):
        tr, va, te = make_audio_loaders()
        for H in (64, 128):
            model = GRUClassifier(40, H, AUDIO_CLASSES).to(device)
            results[f"audio_h{H}"] = train_one(
                f"audio_dense_h{H}", model, tr, va, te, device, args.epochs_audio, 1e-3
            )
    save_json(ROOT / "results" / "phase1_summary.json", results)
    print("PHASE1 DONE", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
