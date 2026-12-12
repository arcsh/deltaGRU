#!/usr/bin/env python3
"""3-seed validation at primary operating points (H=64).

Trains dense baselines, evaluates post-hoc Δ at best≤1% θ, and short delta-FT.
Reports mean ± std and 95% t-interval on test accuracy / Γ.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p1 = _load("phase1_train", ROOT / "scripts" / "phase1_train.py")
p3 = _load("phase3_delta_train", ROOT / "scripts" / "phase3_delta_train.py")

from src.models import DeltaGRUClassifier, GRUClassifier
from src.utils import CKPT, save_json, seed_all


def _mean_std(xs):
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / max(n - 1, 1)
    return mean, math.sqrt(var)


def _ci95(mean, std, n):
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    half = t * std / math.sqrt(n)
    return mean - half, mean + half


def train_dense(name, model, tr, va, te, device, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    best_val, best_state = -1, None
    for _ in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        val = p1.accuracy(model, va, device)
        if val > best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = p1.accuracy(model, te, device)
    path = CKPT / f"{name}.pt"
    torch.save({"model": best_state, "test_acc": test, "val_acc": best_val}, path)
    return test


def eval_posthoc(dense, te, tx, th, device, inp, H, ncls):
    m = DeltaGRUClassifier(inp, H, ncls, tx, th).to(device)
    m.load_dense(dense)
    m.eval()
    correct = total = macs = dense_m = 0
    with torch.no_grad():
        for x, y in te:
            x, y = x.to(device), y.to(device)
            logits, stats = m(x, count=True)
            correct += (logits.argmax(-1) == y).sum().item()
            total += y.numel()
            macs += stats.macs
            dense_m += stats.dense_macs
    return {
        "acc": correct / max(total, 1),
        "gamma": 1 - macs / max(dense_m, 1),
        "mac_ratio": macs / max(dense_m, 1),
        "n": total,
    }


def summarize(label, values_acc, values_gamma=None):
    m, s = _mean_std(values_acc)
    lo, hi = _ci95(m, s, len(values_acc))
    out = {
        "acc_mean": m,
        "acc_std": s,
        "acc_ci95": [lo, hi],
        "acc_all": values_acc,
    }
    if values_gamma is not None:
        gm, gs = _mean_std(values_gamma)
        glo, ghi = _ci95(gm, gs, len(values_gamma))
        out.update(
            {
                "gamma_mean": gm,
                "gamma_std": gs,
                "gamma_ci95": [glo, ghi],
                "gamma_all": values_gamma,
            }
        )
    print(f"{label}: acc={m:.4f}±{s:.4f} CI95=[{lo:.4f},{hi:.4f}]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs-imu", type=int, default=6)
    ap.add_argument("--epochs-audio", type=int, default=5)
    ap.add_argument("--ft-steps", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    H = 64

    picks = json.loads((ROOT / "results" / "phase3_operating_points.json").read_text())
    imu_tx = picks["imu"]["best_1pct"]["theta_x"]
    imu_th = picks["imu"]["best_1pct"]["theta_h"]
    au_tx = picks["audio"]["best_1pct"]["theta_x"]
    au_th = picks["audio"]["best_1pct"]["theta_h"]

    imu_tr, imu_va, imu_te = p1.make_imu_loaders(batch=64)
    au_tr, au_va, au_te = p1.make_audio_loaders(batch=64)

    dense_imu, dense_au = [], []
    post_imu_acc, post_imu_g, post_au_acc, post_au_g = [], [], [], []
    ft_imu_acc, ft_imu_g, ft_au_acc, ft_au_g = [], [], [], []

    for seed in args.seeds:
        print(f"=== seed {seed} ===")
        seed_all(seed)
        m = GRUClassifier(6, H, 6).to(device)
        acc = train_dense(
            f"imu_dense_h{H}_seed{seed}", m, imu_tr, imu_va, imu_te, device, args.epochs_imu, 1e-3
        )
        dense_imu.append(acc)
        print(f"  imu dense {acc:.4f}")
        post = eval_posthoc(m, imu_te, imu_tx, imu_th, device, 6, H, 6)
        post_imu_acc.append(post["acc"])
        post_imu_g.append(post["gamma"])
        imu_tr32 = DataLoader(imu_tr.dataset, 32, True, collate_fn=p1.collate_pad)
        imu_va32 = DataLoader(imu_va.dataset, 32, False, collate_fn=p1.collate_pad)
        imu_te32 = DataLoader(imu_te.dataset, 32, False, collate_fn=p1.collate_pad)
        rec = p3.finetune_delta(
            m,
            imu_tr32,
            imu_va32,
            imu_te32,
            imu_tx,
            imu_th,
            device,
            steps=args.ft_steps,
            name=f"imu_delta_best1pct_h{H}_seed{seed}",
        )
        ft_imu_acc.append(rec["test"]["acc"])
        ft_imu_g.append(rec["test"]["gamma"])

        seed_all(seed)
        m = GRUClassifier(40, H, 12).to(device)
        acc = train_dense(
            f"audio_dense_h{H}_seed{seed}", m, au_tr, au_va, au_te, device, args.epochs_audio, 1e-3
        )
        dense_au.append(acc)
        print(f"  audio dense {acc:.4f}")
        post = eval_posthoc(m, au_te, au_tx, au_th, device, 40, H, 12)
        post_au_acc.append(post["acc"])
        post_au_g.append(post["gamma"])
        au_tr32 = DataLoader(au_tr.dataset, 32, True, collate_fn=p1.collate_pad)
        au_va32 = DataLoader(au_va.dataset, 32, False, collate_fn=p1.collate_pad)
        au_te32 = DataLoader(au_te.dataset, 32, False, collate_fn=p1.collate_pad)
        rec = p3.finetune_delta(
            m,
            au_tr32,
            au_va32,
            au_te32,
            au_tx,
            au_th,
            device,
            steps=args.ft_steps,
            name=f"audio_delta_best1pct_h{H}_seed{seed}",
        )
        ft_au_acc.append(rec["test"]["acc"])
        ft_au_g.append(rec["test"]["gamma"])

    out = {
        "seeds": args.seeds,
        "theta": {
            "imu": {"theta_x": imu_tx, "theta_h": imu_th},
            "audio": {"theta_x": au_tx, "theta_h": au_th},
        },
        "imu_dense": summarize("imu_dense", dense_imu),
        "audio_dense": summarize("audio_dense", dense_au),
        "imu_posthoc_best1pct": summarize("imu_posthoc", post_imu_acc, post_imu_g),
        "audio_posthoc_best1pct": summarize("audio_posthoc", post_au_acc, post_au_g),
        "imu_delta_ft_best1pct": summarize("imu_delta_ft", ft_imu_acc, ft_imu_g),
        "audio_delta_ft_best1pct": summarize("audio_delta_ft", ft_au_acc, ft_au_g),
        "note": "Headline tables use seed-42 phase1/phase3 checkpoints; this file is variability",
    }
    save_json(ROOT / "results" / "multiseed_h64.json", out)
    print("MULTISEED DONE → results/multiseed_h64.json")


if __name__ == "__main__":
    main()
