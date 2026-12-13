#!/usr/bin/env python3
"""End-to-end latency: nn.GRU vs Python DeltaGRU vs native dense/sparse/auto.

Establishes sparsity crossover where sparse native beats dense native and
(when possible) fused nn.GRU. No energy claims.
"""
from __future__ import annotations

import argparse
import json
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
from src.delta_gru import DeltaGRU
from src.models import GRUClassifier
from src.native_delta import (
    MODE_AUTO,
    MODE_DENSE,
    MODE_SPARSE,
    ensure_lib,
    get_lib,
    native_delta_forward,
    native_dense_forward,
    weights_from_gru,
)
from src.utils import CACHE, CKPT, save_json, seed_all


def _percentile(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), p))


def time_fn(fn, warmup=30, repeats=150):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return {
        "median_ms": float(statistics.median(times)),
        "p95_ms": _percentile(times, 95),
        "mean_ms": float(statistics.mean(times)),
        "std_ms": float(statistics.pstdev(times)) if len(times) > 1 else 0.0,
        "n": len(times),
    }


def load_task(task: str, hidden: int, device):
    if task == "imu":
        blob = torch.load(CACHE / "imu_streams.pt", weights_only=False)
        ds = IMUWindowDataset(blob["test"], win=128, hop=64)
        x, _ = ds[0]
        inp, ncls = 6, 6
    else:
        ds = CachedSpeechDataset("testing")
        x, _ = ds[0]
        inp, ncls = 40, 12
    x = x.unsqueeze(0).to(device)
    ckpt = torch.load(CKPT / f"{task}_dense_h{hidden}.pt", weights_only=False)
    dense = GRUClassifier(inp, hidden, ncls).to(device).eval()
    dense.load_state_dict(ckpt["model"])
    return x, dense, inp


def synthetic_keep(T: int, I: int, keep: float, seed: int = 0) -> torch.Tensor:
    """Sequence where each step exactly `round(keep*I)` features jump by 1.0.

    Unchanged features stay bit-identical → Δ=0 at any θ>0. Hidden deltas still
    appear; mac_ratio is measured after the fact.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((T, I), dtype=np.float32)
    cur = rng.standard_normal(I).astype(np.float32) * 0.01
    out[0] = cur
    k = max(0, min(I, int(round(keep * I))))
    for t in range(1, T):
        cur = cur.copy()
        if k:
            idx = rng.choice(I, size=k, replace=False)
            cur[idx] += 1.0
        out[t] = cur
    return torch.from_numpy(out).unsqueeze(0)


def bench_one(x, dense, theta_x, theta_h, warmup, repeats, sparse_keep_frac):
    W_ih, W_hh, b_ih, b_hh = weights_from_gru(dense.gru)
    xp = x.detach().cpu().numpy()
    T = x.shape[1]
    H = dense.hidden_size
    I = dense.input_size

    def nn_fn():
        with torch.no_grad():
            dense.gru(x)

    nn_lat = time_fn(nn_fn, warmup, repeats)

    # Python DeltaGRU
    py = DeltaGRU(I, H, theta_x=theta_x, theta_h=theta_h)
    py.load_from_gru(dense.gru)
    py.eval()

    def py_fn():
        with torch.no_grad():
            py(x)

    py_lat = time_fn(py_fn, warmup, repeats)

    # Native dense GRU (non-delta)
    def nat_dense_gru_fn():
        native_dense_forward(xp, W_ih, W_hh, b_ih, b_hh)

    nat_dense_gru_lat = time_fn(nat_dense_gru_fn, warmup, repeats)

    # Native Delta modes
    mode_lats = {}
    mode_stats = {}
    for name, mode in [("native_dense", MODE_DENSE), ("native_sparse", MODE_SPARSE), ("native_auto", MODE_AUTO)]:

        def make_fn(m=mode):
            def fn():
                native_delta_forward(
                    xp, W_ih, W_hh, b_ih, b_hh, theta_x, theta_h, mode=m, sparse_keep_frac=sparse_keep_frac
                )

            return fn

        mode_lats[name] = time_fn(make_fn(), warmup, repeats)
        _, _, st = native_delta_forward(
            xp, W_ih, W_hh, b_ih, b_hh, theta_x, theta_h, mode=mode, sparse_keep_frac=sparse_keep_frac
        )
        mode_stats[name] = st.as_dict()

    densest = min(
        nn_lat["median_ms"],
        nat_dense_gru_lat["median_ms"],
        mode_lats["native_dense"]["median_ms"],
    )
    best_native = min(mode_lats[k]["median_ms"] for k in mode_lats)
    return {
        "T": T,
        "I": I,
        "H": H,
        "theta_x": theta_x,
        "theta_h": theta_h,
        "nn_gru": nn_lat,
        "python_delta": py_lat,
        "native_dense_gru": nat_dense_gru_lat,
        **{k: mode_lats[k] for k in mode_lats},
        "stats": mode_stats,
        "speedup_native_sparse_vs_nn": nn_lat["median_ms"]
        / max(mode_lats["native_sparse"]["median_ms"], 1e-12),
        "speedup_native_auto_vs_nn": nn_lat["median_ms"]
        / max(mode_lats["native_auto"]["median_ms"], 1e-12),
        "speedup_native_sparse_vs_native_dense": mode_lats["native_dense"]["median_ms"]
        / max(mode_lats["native_sparse"]["median_ms"], 1e-12),
        "speedup_best_native_vs_strongest_dense": densest / max(best_native, 1e-12),
        "strongest_dense_median_ms": densest,
        "analytic_gamma": mode_stats["native_sparse"]["gamma"],
        "analytic_mac_ratio": mode_stats["native_sparse"]["mac_ratio"],
        "auto_sparse_steps": mode_stats["native_auto"]["sparse_steps"],
        "auto_dense_steps": mode_stats["native_auto"]["dense_steps"],
    }


def crossover_sweep(dense, T, I, H, warmup, repeats, sparse_keep_frac):
    """Sweep input-change keep fraction; θ_x=θ_h=1e-6 so only true changes fire.

    Also sweeps real-data θ grid for an on-distribution crossover.
    """
    W_ih, W_hh, b_ih, b_hh = weights_from_gru(dense.gru)
    rows = []
    keeps = [1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02]
    for keep in keeps:
        x = synthetic_keep(T, I, keep, seed=int(keep * 10000) + H)
        xp = x.numpy()
        tx = th = 1e-6
        _, _, st = native_delta_forward(xp, W_ih, W_hh, b_ih, b_hh, tx, th, mode=MODE_SPARSE)
        actual_keep = st.macs / max(st.dense_macs, 1)

        def dense_fn(xp=xp):
            native_delta_forward(xp, W_ih, W_hh, b_ih, b_hh, tx, th, mode=MODE_DENSE)

        def sparse_fn(xp=xp):
            native_delta_forward(xp, W_ih, W_hh, b_ih, b_hh, tx, th, mode=MODE_SPARSE)

        def auto_fn(xp=xp):
            native_delta_forward(
                xp, W_ih, W_hh, b_ih, b_hh, tx, th, mode=MODE_AUTO, sparse_keep_frac=sparse_keep_frac
            )

        def nn_fn(x=x):
            with torch.no_grad():
                dense.gru(x)

        dlat = time_fn(dense_fn, warmup, repeats)
        slat = time_fn(sparse_fn, warmup, repeats)
        alat = time_fn(auto_fn, warmup, repeats)
        nlat = time_fn(nn_fn, warmup, repeats)
        rows.append(
            {
                "target_input_keep": keep,
                "actual_mac_ratio": actual_keep,
                "actual_gamma": 1.0 - actual_keep,
                "native_dense_ms": dlat["median_ms"],
                "native_sparse_ms": slat["median_ms"],
                "native_auto_ms": alat["median_ms"],
                "nn_gru_ms": nlat["median_ms"],
                "sparse_vs_dense": dlat["median_ms"] / max(slat["median_ms"], 1e-12),
                "sparse_vs_nn": nlat["median_ms"] / max(slat["median_ms"], 1e-12),
                "auto_vs_nn": nlat["median_ms"] / max(alat["median_ms"], 1e-12),
            }
        )
        print(
            f"  Γ≈{1-actual_keep:.3f} (mac_ratio={actual_keep:.3f}) "
            f"dense={dlat['median_ms']:.3f} sparse={slat['median_ms']:.3f} "
            f"auto={alat['median_ms']:.3f} nn={nlat['median_ms']:.3f} "
            f"sp/dense={rows[-1]['sparse_vs_dense']:.2f}x sp/nn={rows[-1]['sparse_vs_nn']:.2f}x"
        )
    return rows


def find_crossover(rows, key_a="native_sparse_ms", key_b="native_dense_ms", vs="native_dense"):
    """Highest mac_ratio (lowest Γ) at which sparse median < baseline median.

    Walks from dense (high mac_ratio) to sparse; returns first point where sparse wins,
    or None if sparse never wins / always wins (then reports always_wins flag).
    """
    ordered = sorted(rows, key=lambda z: z["actual_mac_ratio"], reverse=True)
    if not ordered:
        return None
    always = all(r[key_a] < r[key_b] for r in ordered)
    never = all(r[key_a] >= r[key_b] for r in ordered)
    if always:
        r = ordered[0]
        return {
            "mac_ratio": r["actual_mac_ratio"],
            "gamma": r["actual_gamma"],
            "sparse_ms": r[key_a],
            "baseline_ms": r[key_b],
            "vs": vs,
            "note": "sparse_faster_across_sweep",
        }
    if never:
        return {"vs": vs, "note": "sparse_never_faster_in_sweep"}
    prev = None
    for r in ordered:
        if prev is not None and prev[key_a] >= prev[key_b] and r[key_a] < r[key_b]:
            return {
                "mac_ratio": r["actual_mac_ratio"],
                "gamma": r["actual_gamma"],
                "sparse_ms": r[key_a],
                "baseline_ms": r[key_b],
                "vs": vs,
                "note": "first_crossing_from_dense",
            }
        prev = r
    # sparse wins at sparse end only
    for r in sorted(rows, key=lambda z: z["actual_mac_ratio"]):
        if r[key_a] < r[key_b]:
            return {
                "mac_ratio": r["actual_mac_ratio"],
                "gamma": r["actual_gamma"],
                "sparse_ms": r[key_a],
                "baseline_ms": r[key_b],
                "vs": vs,
                "note": "wins_at_or_below",
            }
    return None


def matvec_microbench(H=64, N=64, trials=30000):
    import ctypes

    lib = get_lib()
    cap = 4096
    buf = ctypes.create_string_buffer(cap)
    rc = lib.delta_matvec_crossover(H, N, trials, buf, cap)
    text = buf.value.decode()
    return {"rc": rc, "csv": text, "H": H, "N": N, "trials": trials}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sparse-keep-frac", type=float, default=0.90)
    args = ap.parse_args()

    seed_all(42)
    torch.set_num_threads(max(1, args.threads))
    ensure_lib()
    device = torch.device("cpu")

    picks = {}
    p = ROOT / "results" / "phase3_operating_points.json"
    if p.exists():
        picks = json.loads(p.read_text())

    rows = []
    crossovers = {}

    for task in ("imu", "audio"):
        for H in (64, 128):
            ckpt = CKPT / f"{task}_dense_h{H}.pt"
            if not ckpt.exists():
                print(f"skip missing {ckpt}")
                continue
            x, dense, inp = load_task(task, H, device)
            configs = [(0.0, 0.0, "theta0")]
            if task in picks:
                b = picks[task]["best_1pct"]
                m = picks[task]["mid"]
                configs.append((b["theta_x"], b["theta_h"], "best1pct"))
                configs.append((m["theta_x"], m["theta_h"], "mid"))
            configs += [(0.1, 0.1, "th01"), (0.3, 0.3, "th03")]

            for tx, th, tag in configs:
                print(f"bench {task} H={H} [{tag}] θ=({tx:.4g},{th:.4g})")
                rec = bench_one(x, dense, tx, th, args.warmup, args.repeats, args.sparse_keep_frac)
                rec.update({"task": task, "tag": tag})
                rows.append(rec)
                print(
                    f"  nn={rec['nn_gru']['median_ms']:.3f} py={rec['python_delta']['median_ms']:.3f} "
                    f"natD={rec['native_dense']['median_ms']:.3f} "
                    f"natS={rec['native_sparse']['median_ms']:.3f} "
                    f"auto={rec['native_auto']['median_ms']:.3f} "
                    f"Γ={rec['analytic_gamma']:.3f} "
                    f"sp/nn={rec['speedup_native_sparse_vs_nn']:.2f}x"
                )

            print(f"crossover sweep {task} H={H} T={x.shape[1]}")
            sweep = crossover_sweep(
                dense, x.shape[1], inp, H, max(20, args.warmup // 2), max(80, args.repeats // 2), args.sparse_keep_frac
            )
            cross_nd = find_crossover(sweep, "native_sparse_ms", "native_dense_ms", "native_dense")
            cross_nn = find_crossover(sweep, "native_sparse_ms", "nn_gru_ms", "nn_gru")
            # On-distribution: use real sequence θ tags already in rows
            real_pts = [
                {
                    "tag": r["tag"],
                    "actual_mac_ratio": r["analytic_mac_ratio"],
                    "actual_gamma": r["analytic_gamma"],
                    "native_sparse_ms": r["native_sparse"]["median_ms"],
                    "native_dense_ms": r["native_dense"]["median_ms"],
                    "nn_gru_ms": r["nn_gru"]["median_ms"],
                }
                for r in rows
                if r["task"] == task and r["H"] == H
            ]
            real_nd = find_crossover(real_pts, "native_sparse_ms", "native_dense_ms", "native_dense")
            real_nn = find_crossover(real_pts, "native_sparse_ms", "nn_gru_ms", "nn_gru")
            crossovers[f"{task}_h{H}"] = {
                "synthetic_sweep": sweep,
                "sparse_beats_native_dense_synthetic": cross_nd,
                "sparse_beats_nn_gru_synthetic": cross_nn,
                "real_operating_points": real_pts,
                "sparse_beats_native_dense_real": real_nd,
                "sparse_beats_nn_gru_real": real_nn,
            }
            print(f"  crossover vs native dense (synth): {cross_nd}")
            print(f"  crossover vs nn.GRU (synth): {cross_nn}")
            print(f"  crossover vs native dense (real θ): {real_nd}")
            print(f"  crossover vs nn.GRU (real θ): {real_nn}")

    micro = matvec_microbench(64, 64)
    # Also H=128
    micro128 = matvec_microbench(128, 128)

    out = {
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "sparse_keep_frac_auto": args.sparse_keep_frac,
        "platform": sys.platform,
        "rows": rows,
        "crossovers": crossovers,
        "matvec_microbench_h64": micro,
        "matvec_microbench_h128": micro128,
        "note": "Wall-clock only. No energy. Native = libdeltagru.dylib.",
    }
    save_json(ROOT / "results" / "latency_native.json", out)
    # CSV summary
    lines = [
        "task,H,tag,gamma,nn_ms,python_ms,native_dense_gru_ms,native_dense_ms,native_sparse_ms,native_auto_ms,sp_vs_nn,sp_vs_natD"
    ]
    for r in rows:
        lines.append(
            f"{r['task']},{r['H']},{r['tag']},{r['analytic_gamma']:.4f},"
            f"{r['nn_gru']['median_ms']:.4f},{r['python_delta']['median_ms']:.4f},"
            f"{r['native_dense_gru']['median_ms']:.4f},{r['native_dense']['median_ms']:.4f},"
            f"{r['native_sparse']['median_ms']:.4f},{r['native_auto']['median_ms']:.4f},"
            f"{r['speedup_native_sparse_vs_nn']:.3f},{r['speedup_native_sparse_vs_native_dense']:.3f}"
        )
    (ROOT / "results" / "latency_native.csv").write_text("\n".join(lines) + "\n")
    print("NATIVE BENCH DONE → results/latency_native.json")


if __name__ == "__main__":
    main()
