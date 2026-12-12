#!/usr/bin/env python3
"""End-to-end CPU streaming latency: dense nn.GRU vs DeltaGRU (batch=1).

Keeps three measurement classes separate:
  1) Analytical MAC ratios (from DeltaStats) — not wall-clock
  2) C microbench (c_bench/) — single matvec, not full GRU
  3) This script — actual PyTorch CPU inference latency

Does not claim energy savings.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audio_cached import CachedSpeechDataset
from src.data_imu import IMUWindowDataset
from src.models import DeltaGRUClassifier, GRUClassifier
from src.utils import CACHE, CKPT, save_json, seed_all


def _percentile(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), p))


def time_forward(fn, warmup=20, repeats=100):
    for _ in range(warmup):
        fn()
    # sync-ish: CPU work is synchronous; still fence with a tiny tensor op
    torch.empty(1).fill_(0)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.empty(1).fill_(0)
        times.append((time.perf_counter() - t0) * 1e3)  # ms
    return {
        "median_ms": float(statistics.median(times)),
        "p95_ms": _percentile(times, 95),
        "mean_ms": float(statistics.mean(times)),
        "std_ms": float(statistics.pstdev(times)) if len(times) > 1 else 0.0,
        "n": len(times),
    }


def load_seq(task: str, hidden: int, device):
    if task == "imu":
        blob = torch.load(CACHE / "imu_streams.pt", weights_only=False)
        ds = IMUWindowDataset(blob["test"], win=128, hop=64)
        x, _ = ds[0]
        inp, ncls, name = 6, 6, f"imu_dense_h{hidden}"
    else:
        ds = CachedSpeechDataset("testing")
        x, _ = ds[0]
        inp, ncls, name = 40, 12, f"audio_dense_h{hidden}"
    x = x.unsqueeze(0).to(device)  # (1, T, I)
    ckpt = torch.load(CKPT / f"{name}.pt", weights_only=False)
    dense = GRUClassifier(inp, hidden, ncls).to(device).eval()
    dense.load_state_dict(ckpt["model"])
    return x, dense, inp, ncls


def mac_ratio_on(model, x):
    model.eval()
    with torch.no_grad():
        _, stats = model(x, count=True)
    return stats.macs / max(stats.dense_macs, 1), 1.0 - stats.macs / max(stats.dense_macs, 1)


def bench_config(task, hidden, theta_x, theta_h, device, warmup, repeats):
    x, dense, inp, ncls = load_seq(task, hidden, device)
    T = x.shape[1]

    def dense_fn():
        with torch.no_grad():
            dense(x)

    dense_lat = time_forward(dense_fn, warmup, repeats)

    delta = DeltaGRUClassifier(inp, hidden, ncls, theta_x, theta_h).to(device).eval()
    delta.load_dense(dense)

    def delta_fn():
        with torch.no_grad():
            delta(x)

    delta_lat = time_forward(delta_fn, warmup, repeats)
    mac_r, gamma = mac_ratio_on(delta, x)

    # Thresholding / bookkeeping overhead proxy: Δ at θ=0 vs dense
    delta0 = DeltaGRUClassifier(inp, hidden, ncls, 0.0, 0.0).to(device).eval()
    delta0.load_dense(dense)

    def delta0_fn():
        with torch.no_grad():
            delta0(x)

    delta0_lat = time_forward(delta0_fn, warmup, repeats)

    return {
        "task": task,
        "hidden": hidden,
        "T": T,
        "theta_x": theta_x,
        "theta_h": theta_h,
        "analytic_mac_ratio": mac_r,
        "analytic_gamma": gamma,
        "dense_nn_gru": dense_lat,
        "delta_theta0": delta0_lat,
        "delta": delta_lat,
        "speedup_vs_dense": dense_lat["median_ms"] / max(delta_lat["median_ms"], 1e-12),
        "bookkeeping_overhead_vs_dense": delta0_lat["median_ms"]
        / max(dense_lat["median_ms"], 1e-12),
        "note": "PyTorch CPU batch=1; not energy; not MCU",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=150)
    ap.add_argument("--threads", type=int, default=1, help="torch.set_num_threads")
    args = ap.parse_args()
    seed_all(42)
    torch.set_num_threads(max(1, args.threads))
    device = torch.device(args.device)

    picks_path = ROOT / "results" / "phase3_operating_points.json"
    picks = {}
    if picks_path.exists():
        import json

        picks = json.loads(picks_path.read_text())

    configs = []
    for task in ("imu", "audio"):
        for H in (64, 128):
            # dense / θ=0 bookkeeping
            configs.append((task, H, 0.0, 0.0, "theta0"))
            if task in picks:
                b = picks[task]["best_1pct"]
                m = picks[task]["mid"]
                configs.append((task, H, b["theta_x"], b["theta_h"], "best1pct"))
                configs.append((task, H, m["theta_x"], m["theta_h"], "mid"))
            # fixed sparsity probes
            configs.append((task, H, 0.1, 0.1, "th01"))
            configs.append((task, H, 0.3, 0.3, "th03"))

    # dedupe
    seen = set()
    uniq = []
    for c in configs:
        key = (c[0], c[1], round(c[2], 8), round(c[3], 8))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)

    rows = []
    for task, H, tx, th, tag in uniq:
        ckpt = CKPT / f"{task}_dense_h{H}.pt"
        if not ckpt.exists():
            print(f"skip missing {ckpt.name}")
            continue
        print(f"bench {task} H={H} θ=({tx:.4g},{th:.4g}) [{tag}] …")
        rec = bench_config(task, H, tx, th, device, args.warmup, args.repeats)
        rec["tag"] = tag
        rows.append(rec)
        print(
            f"  dense med={rec['dense_nn_gru']['median_ms']:.3f}ms  "
            f"delta med={rec['delta']['median_ms']:.3f}ms  "
            f"speedup={rec['speedup_vs_dense']:.2f}x  Γ={rec['analytic_gamma']:.3f}"
        )

    out = {
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "platform": sys.platform,
        "rows": rows,
    }
    save_json(ROOT / "results" / "latency_cpu.json", out)
    print("LATENCY DONE", len(rows), "configs → results/latency_cpu.json")


if __name__ == "__main__":
    main()
