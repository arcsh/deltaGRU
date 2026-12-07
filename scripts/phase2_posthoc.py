#!/usr/bin/env python3
"""Phase 2: post-hoc θ_x × θ_h sweep on trained dense weights."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audio_cached import CachedSpeechDataset
from src.data_imu import IMUWindowDataset, load_all_streams
from src.models import DeltaGRUClassifier, GRUClassifier
from src.utils import CKPT, CACHE, log_run, save_json, seed_all


def collate_pad(batch):
    xs, ys = zip(*batch)
    T = max(x.shape[0] for x in xs)
    I = xs[0].shape[1]
    out = torch.zeros(len(xs), T, I)
    for i, x in enumerate(xs):
        out[i, : x.shape[0]] = x
    return out, torch.tensor(ys, dtype=torch.long)


def eval_delta(model, loader, device, max_batches=None):
    model.eval()
    correct = total = 0
    macs = dense = 0
    with torch.no_grad():
        for bi, (x, y) in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            logits, stats = model(x, count=True)
            pred = logits.argmax(-1)
            correct += (pred == y).sum().item()
            total += y.numel()
            macs += stats.macs
            dense += stats.dense_macs
    acc = correct / max(total, 1)
    mac_ratio = macs / max(dense, 1)
    gamma = 1.0 - mac_ratio
    return {
        "acc": acc,
        "macs": macs,
        "dense_macs": dense,
        "mac_ratio": mac_ratio,
        "gamma": gamma,
        "n": total,
    }


def load_dense(name, input_size, hidden, n_classes, device):
    ckpt = torch.load(CKPT / f"{name}.pt", weights_only=False)
    dense = GRUClassifier(input_size, hidden, n_classes)
    dense.load_state_dict(ckpt["model"])
    dense.to(device).eval()
    return dense, ckpt.get("test_acc")


def sweep_task(
    task: str,
    hidden: int,
    loader,
    dense_name: str,
    input_size: int,
    n_classes: int,
    device,
    grid_n: int = 8,
    max_batches: int = 40,
):
    dense, dense_acc = load_dense(dense_name, input_size, hidden, n_classes, device)
    model = DeltaGRUClassifier(input_size, hidden, n_classes).to(device)
    model.load_dense(dense)
    model.eval()

    # log-spaced thresholds; include 0
    thetas = [0.0] + list(np.logspace(-3, 0, grid_n - 1))
    # time one mid config
    model.set_theta(0.05, 0.05)
    t0 = time.time()
    _ = eval_delta(model, loader, device, max_batches=max_batches)
    dt = time.time() - t0
    n_cfg = len(thetas) ** 2
    print(f"{task} h{hidden}: 1 cfg {dt:.1f}s → {n_cfg} cfg ~{dt*n_cfg/60:.1f} min (max_batches={max_batches})")

    rows = []
    for tx in thetas:
        for th in thetas:
            model.set_theta(float(tx), float(th))
            r = eval_delta(model, loader, device, max_batches=max_batches)
            row = {
                "task": task,
                "hidden": hidden,
                "theta_x": float(tx),
                "theta_h": float(th),
                "dense_test_acc": dense_acc,
                **r,
            }
            rows.append(row)
            log_run({"phase": 2, **row})
            print(
                f"  θx={tx:.4g} θh={th:.4g} acc={r['acc']:.4f} Γ={r['gamma']:.3f} mac%={100*r['mac_ratio']:.1f}"
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--max-batches", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    seed_all(42)
    device = torch.device(args.device)

    # IMU test loader
    cache = CACHE / "imu_streams.pt"
    blob = torch.load(cache, weights_only=False)
    imu_ds = IMUWindowDataset(blob["test"], win=128, hop=64)
    imu_loader = DataLoader(imu_ds, batch_size=32, shuffle=False, collate_fn=collate_pad)

    audio_ds = CachedSpeechDataset("testing")
    audio_loader = DataLoader(audio_ds, batch_size=32, shuffle=False, collate_fn=collate_pad)

    all_rows = []
    all_rows += sweep_task(
        "imu", args.hidden, imu_loader, f"imu_dense_h{args.hidden}", 6, 6, device, args.grid, args.max_batches
    )
    all_rows += sweep_task(
        "audio",
        args.hidden,
        audio_loader,
        f"audio_dense_h{args.hidden}",
        40,
        12,
        device,
        args.grid,
        args.max_batches,
    )
    save_json(ROOT / "results" / "phase2_posthoc.json", all_rows)
    print("PHASE2 DONE", len(all_rows), "configs")


if __name__ == "__main__":
    main()
