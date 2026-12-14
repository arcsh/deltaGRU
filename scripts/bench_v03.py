#!/usr/bin/env python3
"""v0.3 benchmark suite: session-optimized native vs v0.2.0 baseline vs nn.GRU.

Preserves v0.2.0 numbers from results/latency_v020_baseline.json when present.
Reports latency, throughput, speedup, analytic Γ, approx-gate accuracy impact.
No energy claims.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audio_cached import CachedSpeechDataset
from src.data_imu import IMUWindowDataset
from src.delta_gru import DeltaGRU
from src.models import GRUClassifier
from src.native_delta import (
    GATE_APPROX,
    GATE_EXACT,
    MODE_AUTO,
    MODE_DENSE,
    MODE_SPARSE,
    DeltaGRUNativeSession,
    ensure_lib,
    get_lib,
    native_delta_forward,
    native_dense_forward,
    rebuild_lib,
    weights_from_gru,
)
from src.utils import CACHE, CKPT, save_json, seed_all


def _percentile(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), p))


def time_fn(fn, warmup=40, repeats=200):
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
    return x, dense, inp, ds


def synthetic_keep(T: int, I: int, keep: float, seed: int = 0) -> torch.Tensor:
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


def mac_rss_mb():
    """macOS ru_maxrss is bytes."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    except Exception:
        return None


@torch.no_grad()
def task_accuracy(task, dense, ds, theta_x, theta_h, gate, mode=MODE_SPARSE):
    W_ih, W_hh, b_ih, b_hh = weights_from_gru(dense.gru)
    sess = DeltaGRUNativeSession(W_ih, W_hh, b_ih, b_hh, theta_x, theta_h, mode, gate=gate)
    correct = total = 0
    for x, y in DataLoader(ds, batch_size=1):
        out, _, _ = sess.run(x.numpy(), reset=True)
        logits = dense.fc(torch.from_numpy(out[-1:]))
        pred = int(logits.argmax(-1).item())
        correct += int(pred == int(y.item()))
        total += 1
    sess.close()
    return correct / max(total, 1), total


def bench_config(x, dense, ds, task, theta_x, theta_h, tag, warmup, repeats, sparse_keep_frac, do_acc):
    W_ih, W_hh, b_ih, b_hh = weights_from_gru(dense.gru)
    xp = x.detach().cpu().numpy()
    T = x.shape[1]
    H = dense.hidden_size
    I = dense.input_size

    def nn_fn():
        with torch.no_grad():
            dense.gru(x)

    nn_lat = time_fn(nn_fn, warmup, repeats)

    py = DeltaGRU(I, H, theta_x=theta_x, theta_h=theta_h)
    py.load_from_gru(dense.gru)
    py.eval()

    def py_fn():
        with torch.no_grad():
            py(x)

    # Python path expensive — fewer repeats at high H
    py_reps = min(repeats, 80)
    py_lat = time_fn(py_fn, min(warmup, 20), py_reps)

    def nat_dense_gru_fn():
        native_dense_forward(xp, W_ih, W_hh, b_ih, b_hh)

    nat_dense_gru_lat = time_fn(nat_dense_gru_fn, warmup, repeats)

    mode_lats = {}
    mode_stats = {}
    sessions = {}
    for name, mode in [("native_dense", MODE_DENSE), ("native_sparse", MODE_SPARSE), ("native_auto", MODE_AUTO)]:
        sess = DeltaGRUNativeSession(
            W_ih, W_hh, b_ih, b_hh, theta_x, theta_h, mode, sparse_keep_frac, GATE_EXACT
        )
        sessions[name] = sess

        def make_fn(s=sess):
            def fn():
                s.run(xp, reset=True)

            return fn

        mode_lats[name] = time_fn(make_fn(), warmup, repeats)
        _, _, st = sess.run(xp, reset=True)
        mode_stats[name] = st.as_dict()

    # one-shot (repack each call) — v0.2-style API cost
    def oneshot_sparse():
        native_delta_forward(xp, W_ih, W_hh, b_ih, b_hh, theta_x, theta_h, mode=MODE_SPARSE)

    oneshot_lat = time_fn(oneshot_sparse, warmup, repeats)

    # approx gates (session)
    sess_approx = DeltaGRUNativeSession(
        W_ih, W_hh, b_ih, b_hh, theta_x, theta_h, MODE_SPARSE, sparse_keep_frac, GATE_APPROX
    )
    approx_lat = time_fn(lambda: sess_approx.run(xp, reset=True), warmup, repeats)
    out_e, _, _ = sessions["native_sparse"].run(xp, reset=True)
    out_a, _, _ = sess_approx.run(xp, reset=True)
    approx_max_abs = float(np.max(np.abs(out_e - out_a)))

    acc = {}
    if do_acc and tag in ("best1pct", "theta0"):
        acc["exact"], n = task_accuracy(task, dense, ds, theta_x, theta_h, GATE_EXACT)
        acc["approx"], _ = task_accuracy(task, dense, ds, theta_x, theta_h, GATE_APPROX)
        with torch.no_grad():
            # dense classifier
            correct = total = 0
            for xb, yb in DataLoader(ds, batch_size=1):
                pred = int(dense(xb).argmax(-1).item())
                correct += int(pred == int(yb.item()))
                total += 1
            acc["dense_nn"] = correct / max(total, 1)
            acc["n"] = total

    for s in list(sessions.values()) + [sess_approx]:
        s.close()

    densest = min(nn_lat["median_ms"], nat_dense_gru_lat["median_ms"], mode_lats["native_dense"]["median_ms"])
    best_native = min(mode_lats[k]["median_ms"] for k in mode_lats)
    frames = T
    return {
        "T": T,
        "I": I,
        "H": H,
        "theta_x": theta_x,
        "theta_h": theta_h,
        "tag": tag,
        "task": task,
        "nn_gru": nn_lat,
        "python_delta": py_lat,
        "native_dense_gru": nat_dense_gru_lat,
        **mode_lats,
        "native_sparse_oneshot": oneshot_lat,
        "native_sparse_approx": approx_lat,
        "approx_max_abs_vs_exact": approx_max_abs,
        "stats": mode_stats,
        "accuracy": acc,
        "throughput_native_sparse_fps": 1000.0 / max(mode_lats["native_sparse"]["median_ms"], 1e-12),
        "throughput_frames_per_sec": frames * 1000.0 / max(mode_lats["native_sparse"]["median_ms"], 1e-12),
        "speedup_native_sparse_vs_nn": nn_lat["median_ms"] / max(mode_lats["native_sparse"]["median_ms"], 1e-12),
        "speedup_native_sparse_vs_native_dense": mode_lats["native_dense"]["median_ms"]
        / max(mode_lats["native_sparse"]["median_ms"], 1e-12),
        "speedup_best_native_vs_strongest_dense": densest / max(best_native, 1e-12),
        "analytic_gamma": mode_stats["native_sparse"]["gamma"],
        "analytic_mac_ratio": mode_stats["native_sparse"]["mac_ratio"],
        "ops_avoided_frac": mode_stats["native_sparse"]["gamma"],
    }


def crossover_sweep(dense, T, I, H, warmup, repeats, sparse_keep_frac):
    W_ih, W_hh, b_ih, b_hh = weights_from_gru(dense.gru)
    rows = []
    keeps = [1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02]
    for keep in keeps:
        x = synthetic_keep(T, I, keep, seed=int(keep * 10000) + H)
        xp = x.numpy()
        tx = th = 1e-6
        sess_d = DeltaGRUNativeSession(W_ih, W_hh, b_ih, b_hh, tx, th, MODE_DENSE)
        sess_s = DeltaGRUNativeSession(W_ih, W_hh, b_ih, b_hh, tx, th, MODE_SPARSE)
        sess_a = DeltaGRUNativeSession(
            W_ih, W_hh, b_ih, b_hh, tx, th, MODE_AUTO, sparse_keep_frac
        )
        _, _, st = sess_s.run(xp, reset=True)
        actual_keep = st.macs / max(st.dense_macs, 1)

        dlat = time_fn(lambda: sess_d.run(xp, reset=True), warmup, repeats)
        slat = time_fn(lambda: sess_s.run(xp, reset=True), warmup, repeats)
        alat = time_fn(lambda: sess_a.run(xp, reset=True), warmup, repeats)

        def nn_fn(x=x):
            with torch.no_grad():
                dense.gru(x)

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
            }
        )
        print(
            f"  Γ≈{1-actual_keep:.3f} dense={dlat['median_ms']:.3f} sparse={slat['median_ms']:.3f} "
            f"nn={nlat['median_ms']:.3f} sp/d={rows[-1]['sparse_vs_dense']:.2f}x"
        )
        sess_d.close()
        sess_s.close()
        sess_a.close()
    return rows


def matvec_microbench(H=64, N=64, trials=30000):
    import ctypes

    lib = get_lib()
    cap = 4096
    buf = ctypes.create_string_buffer(cap)
    rc = lib.delta_matvec_crossover(H, N, trials, buf, cap)
    return {"rc": rc, "csv": buf.value.decode(), "H": H, "N": N, "trials": trials}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sparse-keep-frac", type=float, default=0.90)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-acc", action="store_true", help="skip full-test accuracy (faster)")
    ap.add_argument("--skip-crossover", action="store_true")
    args = ap.parse_args()

    seed_all(42)
    torch.set_num_threads(max(1, args.threads))
    if args.rebuild:
        rebuild_lib()
    else:
        ensure_lib()
    device = torch.device("cpu")

    picks = {}
    p = ROOT / "results" / "phase3_operating_points.json"
    if p.exists():
        picks = json.loads(p.read_text())

    v020 = {}
    vp = ROOT / "results" / "latency_v020_baseline.json"
    if vp.exists():
        blob = json.loads(vp.read_text())
        v020 = {(r["task"], r["H"], r["tag"]): r for r in blob.get("rows", [])}

    rows = []
    crossovers = {}
    rss0 = mac_rss_mb()

    for task in ("imu", "audio"):
        for H in (64, 128):
            ckpt = CKPT / f"{task}_dense_h{H}.pt"
            if not ckpt.exists():
                print(f"skip missing {ckpt}")
                continue
            x, dense, inp, ds = load_task(task, H, device)
            configs = [(0.0, 0.0, "theta0")]
            if task in picks:
                b = picks[task]["best_1pct"]
                m = picks[task]["mid"]
                configs.append((b["theta_x"], b["theta_h"], "best1pct"))
                configs.append((m["theta_x"], m["theta_h"], "mid"))
            configs += [(0.1, 0.1, "th01"), (0.3, 0.3, "th03")]

            for tx, th, tag in configs:
                do_acc = (not args.skip_acc) and tag == "best1pct" and H == 64
                print(f"bench {task} H={H} [{tag}] θ=({tx:.4g},{th:.4g})")
                rec = bench_config(
                    x, dense, ds, task, tx, th, tag, args.warmup, args.repeats, args.sparse_keep_frac, do_acc
                )
                key = (task, H, tag)
                if key in v020:
                    old = v020[key]["native_sparse"]["median_ms"]
                    rec["v020_native_sparse_ms"] = old
                    rec["speedup_vs_v020_sparse"] = old / max(rec["native_sparse"]["median_ms"], 1e-12)
                rows.append(rec)
                print(
                    f"  nn={rec['nn_gru']['median_ms']:.3f} "
                    f"natS={rec['native_sparse']['median_ms']:.3f} "
                    f"oneshot={rec['native_sparse_oneshot']['median_ms']:.3f} "
                    f"Γ={rec['analytic_gamma']:.3f} "
                    f"sp/nn={rec['speedup_native_sparse_vs_nn']:.2f}x "
                    f"vs_v02={rec.get('speedup_vs_v020_sparse', float('nan')):.2f}x"
                )
                if rec["accuracy"]:
                    print(
                        f"  acc dense={rec['accuracy'].get('dense_nn', float('nan')):.4f} "
                        f"exact={rec['accuracy'].get('exact', float('nan')):.4f} "
                        f"approx={rec['accuracy'].get('approx', float('nan')):.4f}"
                    )

            if not args.skip_crossover:
                print(f"crossover sweep {task} H={H}")
                sweep = crossover_sweep(
                    dense,
                    x.shape[1],
                    inp,
                    H,
                    max(20, args.warmup // 2),
                    max(80, args.repeats // 2),
                    args.sparse_keep_frac,
                )
                crossovers[f"{task}_h{H}"] = {"synthetic_sweep": sweep}

    micro = matvec_microbench(64, 64)
    micro128 = matvec_microbench(128, 128)
    rss1 = mac_rss_mb()

    out = {
        "version": "v0.3.0",
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "sparse_keep_frac_auto": args.sparse_keep_frac,
        "platform": sys.platform,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "rows": rows,
        "crossovers": crossovers,
        "matvec_microbench_h64": micro,
        "matvec_microbench_h128": micro128,
        "rss_mb_start": rss0,
        "rss_mb_end": rss1,
        "note": "Wall-clock only. No energy. Session API = packed-once handle. Exact gates = math-preserving.",
        "rejected_opts": [
            {
                "name": "soft-sigmoid + Padé tanh (GATE_APPROX)",
                "reason": "task accuracy collapse (audio ~-61pp, IMU ~-6pp at best≤1% θ); kept opt-in only",
            },
            {
                "name": "fused 3-gate sparse axpy / interleaved weights",
                "reason": "slower than separate column updates at Γ≳0.5 (L1 write thrash)",
            },
            {
                "name": "bitset change tracking",
                "reason": "compact (idx,val) already optimal; bitset adds build cost, no traversal win at H≤128",
            },
        ],
    }
    save_json(ROOT / "results" / "latency_v03.json", out)

    lines = [
        "task,H,tag,gamma,nn_ms,python_ms,nat_dense_gru_ms,nat_dense_ms,nat_sparse_ms,nat_auto_ms,"
        "oneshot_ms,approx_ms,sp_vs_nn,sp_vs_natD,vs_v020,fps"
    ]
    for r in rows:
        lines.append(
            f"{r['task']},{r['H']},{r['tag']},{r['analytic_gamma']:.4f},"
            f"{r['nn_gru']['median_ms']:.4f},{r['python_delta']['median_ms']:.4f},"
            f"{r['native_dense_gru']['median_ms']:.4f},{r['native_dense']['median_ms']:.4f},"
            f"{r['native_sparse']['median_ms']:.4f},{r['native_auto']['median_ms']:.4f},"
            f"{r['native_sparse_oneshot']['median_ms']:.4f},{r['native_sparse_approx']['median_ms']:.4f},"
            f"{r['speedup_native_sparse_vs_nn']:.3f},{r['speedup_native_sparse_vs_native_dense']:.3f},"
            f"{r.get('speedup_vs_v020_sparse', float('nan')):.3f},"
            f"{r['throughput_native_sparse_fps']:.1f}"
        )
    (ROOT / "results" / "latency_v03.csv").write_text("\n".join(lines) + "\n")
    # also refresh latency_native.json as current
    save_json(ROOT / "results" / "latency_native.json", out)
    (ROOT / "results" / "latency_native.csv").write_text("\n".join(lines) + "\n")
    print("V03 BENCH DONE → results/latency_v03.json")


if __name__ == "__main__":
    main()
