#!/usr/bin/env python3
"""Phase 4: generate all figures from results/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audio import build_stream, find_sc_root, log_mel
from src.data_imu import ACTIVITY
from src.models import DeltaGRUClassifier, GRUClassifier
from src.utils import CKPT, CACHE, seed_all

FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)
DPI = 200


def save(fig, name):
    path = FIGS / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def fig_pareto():
    rows = json.loads((ROOT / "results" / "phase2_posthoc.json").read_text())
    p3 = json.loads((ROOT / "results" / "phase3_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task in zip(axes, ("imu", "audio")):
        sub = [r for r in rows if r["task"] == task]
        ax.scatter(
            [r["mac_ratio"] for r in sub],
            [r["acc"] for r in sub],
            c="0.5",
            s=18,
            label="post-hoc δ",
            alpha=0.7,
        )
        # dense
        d = next(r for r in sub if r["theta_x"] == 0 and r["theta_h"] == 0)
        ax.scatter([1.0], [d["acc"]], c="k", s=60, marker="*", label="dense")
        # delta-ft
        for rec in p3["delta_ft"]:
            if not rec["name"].startswith(task):
                continue
            ax.scatter(
                [rec["test"]["mac_ratio"]],
                [rec["test"]["acc"]],
                c="C1",
                s=40,
                marker="D",
                zorder=5,
            )
        # prune
        for rec in p3["prune"]:
            if not rec["name"].startswith(task):
                continue
            ax.scatter(
                [rec["test"]["mac_ratio"]],
                [rec["test"]["acc"]],
                c="C3",
                s=40,
                marker="x",
                zorder=5,
            )
        ax.scatter([], [], c="C1", marker="D", label="delta-trained")
        ax.scatter([], [], c="C3", marker="x", label="static prune")
        ax.set_xlabel("ops / dense ops")
        ax.set_ylabel("accuracy")
        ax.set_title(task.upper())
        ax.set_xlim(-0.02, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Accuracy vs operations (Pareto)")
    save(fig, "fig2_pareto.png")


def fig_heatmaps():
    rows = json.loads((ROOT / "results" / "phase2_posthoc.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, task in enumerate(("imu", "audio")):
        sub = [r for r in rows if r["task"] == task]
        txs = sorted(set(r["theta_x"] for r in sub))
        ths = sorted(set(r["theta_h"] for r in sub))
        acc = np.zeros((len(ths), len(txs)))
        gam = np.zeros_like(acc)
        for r in sub:
            i = ths.index(r["theta_h"])
            j = txs.index(r["theta_x"])
            acc[i, j] = r["acc"]
            gam[i, j] = r["gamma"]
        for row, (mat, title, cmap) in enumerate(
            [(acc, "accuracy", "viridis"), (gam, "temporal sparsity Γ", "magma")]
        ):
            ax = axes[row, col]
            im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap)
            ax.set_xticks(range(len(txs)))
            ax.set_yticks(range(len(ths)))
            ax.set_xticklabels([f"{t:.3g}" for t in txs], rotation=45, fontsize=7)
            ax.set_yticklabels([f"{t:.3g}" for t in ths], fontsize=7)
            ax.set_xlabel("θ_x")
            ax.set_ylabel("θ_h")
            ax.set_title(f"{task.upper()} {title}")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save(fig, "fig3_theta_heatmaps.png")


def fig_sparsity_bars():
    p3 = json.loads((ROOT / "results" / "phase3_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    imu = p3["signal"]["imu"]
    names = list(imu.keys())
    gammas = [imu[n]["gamma"] for n in names]
    axes[0].bar(range(len(names)), gammas, color="C0")
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("temporal sparsity Γ")
    axes[0].set_title("IMU: Γ by activity")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, axis="y", alpha=0.3)

    au = p3["signal"]["audio"]
    names = list(au.keys())
    gammas = [au[n]["gamma"] for n in names]
    axes[1].bar(range(len(names)), gammas, color="C2")
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("temporal sparsity Γ")
    axes[1].set_title("Audio: Γ by frame type")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig4_sparsity_by_class.png")


def fig_headline_imu():
    seed_all(42)
    blob = torch.load(CACHE / "imu_streams.pt", weights_only=False)
    # pick a test stream ~60s
    st = max(blob["test"], key=lambda s: len(s["x"]))
    n = min(len(st["x"]), 50 * 60)  # 60s @ 50Hz
    x_np = st["x"][:n]
    y = st["y"][:n]
    # load model at best1pct θ
    picks = json.loads((ROOT / "results" / "phase3_operating_points.json").read_text())
    tx = picks["imu"]["best_1pct"]["theta_x"]
    th = picks["imu"]["best_1pct"]["theta_h"]
    ckpt = torch.load(CKPT / "imu_dense_h64.pt", weights_only=False)
    dense = GRUClassifier(6, 64, 6)
    dense.load_state_dict(ckpt["model"])
    model = DeltaGRUClassifier(6, 64, 6, tx, th)
    model.load_dense(dense)
    model.eval()
    from src.delta_gru import DeltaStats

    x = torch.from_numpy(x_np).unsqueeze(0)
    cell = model.gru.cell
    state = cell.init_state(1, x.device, x.dtype)
    macs = []
    masks = []
    with torch.no_grad():
        for t in range(n):
            stats = DeltaStats()
            _, state = cell.forward_step(x[:, t], state, count=True, record=True, stats=stats)
            macs.append(stats.per_step_macs[0] if stats.per_step_macs else stats.macs)
            if stats.per_step_update_mask:
                masks.append(stats.per_step_update_mask[0])
    macs = np.array(macs)
    dense_mac = cell.dense_macs_per_step()
    t_sec = np.arange(n) / 50.0

    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t_sec, x_np[:, 0], lw=0.6, label="acc_x")
    axes[0].plot(t_sec, x_np[:, 3], lw=0.6, alpha=0.7, label="gyro_x")
    axes[0].set_ylabel("signal (norm)")
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_title("IMU stream (~60 s): signal, activity, ops")

    # activity as colored spans
    axes[1].imshow(
        y[None, :],
        aspect="auto",
        extent=[0, t_sec[-1], 0, 1],
        cmap="tab10",
        vmin=0,
        vmax=9,
        interpolation="nearest",
    )
    axes[1].set_yticks([])
    axes[1].set_ylabel("activity")

    axes[2].plot(t_sec, 100 * macs / dense_mac, lw=0.7, color="C3")
    axes[2].set_ylabel("% dense ops")
    axes[2].set_xlabel("time (s)")
    axes[2].set_ylim(0, 105)
    fig.tight_layout()
    save(fig, "fig1a_headline_imu.png")

    # raster
    if masks:
        M = np.stack(masks, axis=1)  # H x T
        # subsample time for readability
        step = max(1, M.shape[1] // 800)
        Ms = M[:, ::step]
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.imshow(Ms, aspect="auto", cmap="Greys", interpolation="nearest", origin="lower")
        ax.set_xlabel("time (subsampled frames)")
        ax.set_ylabel("hidden unit")
        ax.set_title(f"IMU hidden-update raster (θx={tx:.3g}, θh={th:.3g})")
        save(fig, "fig5_neuron_raster_imu.png")


def fig_headline_audio():
    seed_all(42)
    picks = json.loads((ROOT / "results" / "phase3_operating_points.json").read_text())
    tx = picks["audio"]["best_1pct"]["theta_x"]
    th = picks["audio"]["best_1pct"]["theta_h"]
    stream_path = CACHE / "audio_stream_demo.pt"
    if stream_path.exists():
        stream = torch.load(stream_path, weights_only=False)
    else:
        stream = build_stream(find_sc_root(), 45.0, seed=7, split="testing")
    feat = stream["x"]
    tag = stream["tag"]
    n = len(feat)
    ckpt = torch.load(CKPT / "audio_dense_h64.pt", weights_only=False)
    dense = GRUClassifier(40, 64, 12)
    dense.load_state_dict(ckpt["model"])
    model = DeltaGRUClassifier(40, 64, 12, tx, th)
    model.load_dense(dense)
    model.eval()
    from src.delta_gru import DeltaStats

    x = torch.from_numpy(feat).unsqueeze(0)
    cell = model.gru.cell
    state = cell.init_state(1, x.device, x.dtype)
    macs = []
    masks = []
    with torch.no_grad():
        for t in range(n):
            stats = DeltaStats()
            _, state = cell.forward_step(x[:, t], state, count=True, record=True, stats=stats)
            macs.append(stats.per_step_macs[0])
            masks.append(stats.per_step_update_mask[0])
    macs = np.array(macs)
    dense_mac = cell.dense_macs_per_step()
    # time axis: hop 10ms
    t_sec = np.arange(n) * 0.01

    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    axes[0].imshow(
        feat.T,
        aspect="auto",
        origin="lower",
        extent=[0, t_sec[-1], 0, 40],
        cmap="magma",
    )
    axes[0].set_ylabel("mel bin")
    axes[0].set_title("Audio stream: log-mel, frame type, ops")

    axes[1].imshow(
        tag[None, :],
        aspect="auto",
        extent=[0, t_sec[-1], 0, 1],
        cmap="coolwarm",
        vmin=0,
        vmax=2,
        interpolation="nearest",
    )
    axes[1].set_yticks([])
    axes[1].set_ylabel("sil/noise/speech")

    axes[2].plot(t_sec, 100 * macs / dense_mac, lw=0.7, color="C3")
    axes[2].set_ylabel("% dense ops")
    axes[2].set_xlabel("time (s)")
    axes[2].set_ylim(0, 105)
    fig.tight_layout()
    save(fig, "fig1b_headline_audio.png")

    M = np.stack(masks, axis=1)
    step = max(1, M.shape[1] // 800)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.imshow(M[:, ::step], aspect="auto", cmap="Greys", interpolation="nearest", origin="lower")
    ax.set_xlabel("time (subsampled frames)")
    ax.set_ylabel("hidden unit")
    ax.set_title(f"Audio hidden-update raster (θx={tx:.3g}, θh={th:.3g})")
    save(fig, "fig5_neuron_raster_audio.png")


def fig_c_bench():
    csv = ROOT / "results" / "c_bench.csv"
    if not csv.exists():
        return
    data = np.loadtxt(csv, delimiter=",", skiprows=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(data[:, 0], data[:, 3], "o-", label="dense/sparse speedup")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    # crossover
    above = np.where(data[:, 3] > 1.0)[0]
    if len(above):
        ax.axvline(data[above[0], 0], color="C1", ls=":", label=f"crossover≈{data[above[0],0]:.2f}")
    ax.set_xlabel("sparsity (fraction zeros in Δ)")
    ax.set_ylabel("speedup")
    ax.set_title("C column-skipping matvec (H=N=64)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "fig6_c_speedup.png")


def main():
    seed_all(42)
    fig_pareto()
    fig_heatmaps()
    fig_sparsity_bars()
    fig_headline_imu()
    fig_headline_audio()
    fig_c_bench()
    print("FIGURES DONE")


if __name__ == "__main__":
    main()
