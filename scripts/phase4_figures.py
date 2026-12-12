#!/usr/bin/env python3
"""Phase 4: research-grade Matplotlib figures from validated results/.

Design rules (enforced here):
  - colourblind-safe Okabe–Ito palette; consistent series colours
  - spacious figures; legends outside axes; no overlapping labels
  - overcrowded multi-panels split into separate PNGs
  - axis notes "(higher/lower is better)"; plain-English takeaway
  - PNG only at high DPI; never alter experimental numbers
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audio import build_stream, find_sc_root
from src.models import DeltaGRUClassifier, GRUClassifier
from src.utils import CACHE, CKPT, seed_all

FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)
DPI = 300

# Okabe–Ito (colourblind-safe) + neutrals
C = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#999999",
    "light": "#DDDDDD",
}

# Model-family colours (consistent across figures)
COL_DENSE = C["black"]
COL_POSTHOC = C["gray"]
COL_DELTA = C["vermillion"]
COL_PRUNE = C["blue"]
COL_OPS = C["vermillion"]
COL_SIGNAL_A = C["blue"]
COL_SIGNAL_B = C["orange"]

ACT_COLORS = {
    0: C["light"],
    1: C["orange"],  # WALKING
    2: C["yellow"],  # WALKING_UPSTAIRS
    3: C["vermillion"],  # WALKING_DOWNSTAIRS
    4: C["purple"],  # SITTING
    5: C["blue"],  # STANDING
    6: C["green"],  # LAYING
}
ACT_SHORT = {
    0: "unlabeled",
    1: "walking",
    2: "upstairs",
    3: "downstairs",
    4: "sitting",
    5: "standing",
    6: "lying",
}

TAG_COLORS = {0: C["green"], 1: C["orange"], 2: C["blue"]}  # silence / noise / speech
TAG_NAMES = {0: "silence", 1: "noise", 2: "speech"}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "lines.linewidth": 1.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    path = FIGS / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.35, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def takeaway(fig: plt.Figure, text: str, y: float = -0.02) -> None:
    """One plain-English sentence under the figure."""
    fig.text(
        0.5,
        y,
        text,
        ha="center",
        va="top",
        fontsize=10,
        color="#333333",
        wrap=True,
    )


def load_json(name: str):
    return json.loads((ROOT / "results" / name).read_text())


def fmt_theta(v: float) -> str:
    if v == 0:
        return "0"
    if v >= 1:
        return f"{v:.0f}"
    if v >= 0.1:
        return f"{v:.1g}"
    return f"{v:.3g}"


# ---------------------------------------------------------------------------
# Fig 1a — IMU headline stream
# ---------------------------------------------------------------------------
def _imu_headline_window(blob, win=50 * 60, hop=50 * 5):
    """Pick a real ~60 s test window that shows both locomotion and posture.

    Does not alter measurements — only chooses which contiguous window to plot.
    """
    best = None
    for st in blob["test"]:
        y_all = st["y"]
        n = len(y_all)
        if n < win:
            continue
        for start in range(0, n - win + 1, hop):
            yw = y_all[start : start + win]
            labs = {int(v) for v in np.unique(yw) if v > 0}
            has_loc = bool(labs & {1, 2, 3})
            has_pos = bool(labs & {4, 5, 6})
            if not (has_loc and has_pos):
                continue
            loc = float(np.isin(yw, [1, 2, 3]).mean())
            pos = float(np.isin(yw, [4, 5, 6]).mean())
            score = min(loc, pos) * len(labs)
            if best is None or score > best[0]:
                best = (score, st, start)
    if best is None:
        st = max(blob["test"], key=lambda s: len(s["x"]))
        return st["x"][:win], st["y"][:win]
    _, st, start = best
    return st["x"][start : start + win], st["y"][start : start + win]


def fig_headline_imu():
    seed_all(42)
    blob = torch.load(CACHE / "imu_streams.pt", weights_only=False)
    x_np, y = _imu_headline_window(blob)
    n = len(x_np)
    picks = load_json("phase3_operating_points.json")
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
    macs, masks = [], []
    with torch.no_grad():
        for t in range(n):
            stats = DeltaStats()
            _, state = cell.forward_step(x[:, t], state, count=True, record=True, stats=stats)
            macs.append(stats.per_step_macs[0] if stats.per_step_macs else stats.macs)
            if stats.per_step_update_mask:
                masks.append(stats.per_step_update_mask[0])
    macs = np.asarray(macs, dtype=np.float64)
    dense_mac = cell.dense_macs_per_step()
    pct = 100.0 * macs / dense_mac
    t_sec = np.arange(n) / 50.0

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14.5, 9.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 0.7, 1.8], "hspace": 0.28},
    )
    fig.subplots_adjust(right=0.78, top=0.88, bottom=0.12)

    axes[0].plot(t_sec, x_np[:, 0], lw=1.0, color=COL_SIGNAL_A, label="acc_x (accelerometer)")
    axes[0].plot(t_sec, x_np[:, 3], lw=1.0, color=COL_SIGNAL_B, alpha=0.9, label="gyro_x (gyroscope)")
    axes[0].set_ylabel("z-scored signal")
    axes[0].set_title(
        f"Waist IMU, about 60 seconds at 50 Hz\n"
        f"DeltaGRU only updates when a change clears θ_x={fmt_theta(tx)}, θ_h={fmt_theta(th)}",
        pad=10,
    )
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, frameon=False)
    lo = float(np.percentile(x_np[:, [0, 3]], 1))
    hi = float(np.percentile(x_np[:, [0, 3]], 99))
    axes[0].set_ylim(lo - 0.4, hi + 0.4)

    # Activity strip with discrete colours
    cmap = ListedColormap([ACT_COLORS[i] for i in range(7)])
    axes[1].imshow(
        y[None, :],
        aspect="auto",
        extent=[0, t_sec[-1], 0, 1],
        cmap=cmap,
        vmin=-0.5,
        vmax=6.5,
        interpolation="nearest",
    )
    axes[1].set_yticks([])
    axes[1].set_ylabel("activity")
    axes[1].grid(False)
    present = sorted({int(v) for v in np.unique(y) if int(v) in ACT_SHORT})
    handles = [Patch(facecolor=ACT_COLORS[i], edgecolor="none", label=ACT_SHORT[i]) for i in present]
    axes[1].legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.3),
        borderaxespad=0,
        frameon=False,
        ncol=1,
        title="activity",
    )

    axes[2].fill_between(t_sec, 0, pct, color=COL_OPS, alpha=0.25, linewidth=0)
    axes[2].plot(t_sec, pct, lw=1.0, color=COL_OPS)
    axes[2].set_ylabel("% of dense ops\n(lower is better)")
    axes[2].set_xlabel("time (s)")
    axes[2].set_ylim(0, 105)
    axes[2].set_xlim(0, t_sec[-1])

    takeaway(
        fig,
        "Still frames (lying, sitting) drop the work near zero. Walking keeps the counter busy.",
        y=-0.01,
    )
    save(fig, "fig1a_headline_imu.png")

    if masks:
        _raster(
            masks,
            sample_hz=50.0,
            title=(
                "Which hidden units update on the IMU stream\n"
                f"black = updated that frame   θ_x={fmt_theta(tx)}, θ_h={fmt_theta(th)}"
            ),
            takeaway_text=(
                "Long stretches go dark. Then whole groups of units wake up together when motion comes back."
            ),
            out="fig5_neuron_raster_imu.png",
        )


def _raster(masks, sample_hz: float, title: str, takeaway_text: str, out: str):
    M = np.stack(masks, axis=1)  # (H, T)
    T = M.shape[1]
    # Cap width while keeping real time axis (seconds)
    max_cols = 900
    step = max(1, T // max_cols)
    M_show = M[:, ::step]
    t_end = (T - 1) / sample_hz

    fig, ax = plt.subplots(figsize=(14.0, 5.2))
    ax.imshow(
        M_show,
        aspect="auto",
        cmap="Greys",
        interpolation="nearest",
        origin="lower",
        extent=[0, t_end, 0, M.shape[0]],
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("hidden unit index")
    ax.set_title(title, pad=12)
    ax.grid(False)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    takeaway(fig, takeaway_text, y=-0.04)
    save(fig, out)


# ---------------------------------------------------------------------------
# Fig 1b — Audio headline stream
# ---------------------------------------------------------------------------
def fig_headline_audio():
    seed_all(42)
    picks = load_json("phase3_operating_points.json")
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
    macs, masks = [], []
    with torch.no_grad():
        for t in range(n):
            stats = DeltaStats()
            _, state = cell.forward_step(x[:, t], state, count=True, record=True, stats=stats)
            macs.append(stats.per_step_macs[0])
            masks.append(stats.per_step_update_mask[0])
    macs = np.asarray(macs, dtype=np.float64)
    dense_mac = cell.dense_macs_per_step()
    pct = 100.0 * macs / dense_mac
    t_sec = np.arange(n) * 0.01  # 10 ms hop

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14.5, 9.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.6, 0.7, 1.8], "hspace": 0.28},
    )
    fig.subplots_adjust(right=0.78, top=0.88, bottom=0.12)

    im = axes[0].imshow(
        feat.T,
        aspect="auto",
        origin="lower",
        extent=[0, t_sec[-1], 0, 40],
        cmap="magma",
    )
    axes[0].set_ylabel("mel frequency bin")
    axes[0].set_title(
        f"Synthetic audio: speech, noise, and silence glued together\n"
        f"DeltaGRU only updates when a change clears θ_x={fmt_theta(tx)}, θ_h={fmt_theta(th)}",
        pad=10,
    )
    axes[0].grid(False)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.025, pad=0.08)
    cbar.set_label("log-mel energy", rotation=270, labelpad=16)

    cmap = ListedColormap([TAG_COLORS[i] for i in range(3)])
    axes[1].imshow(
        tag[None, :],
        aspect="auto",
        extent=[0, t_sec[-1], 0, 1],
        cmap=cmap,
        vmin=-0.5,
        vmax=2.5,
        interpolation="nearest",
    )
    axes[1].set_yticks([])
    axes[1].set_ylabel("frame type")
    axes[1].grid(False)
    handles = [Patch(facecolor=TAG_COLORS[i], label=TAG_NAMES[i]) for i in range(3)]
    axes[1].legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.35),
        borderaxespad=0,
        frameon=False,
        title="frame type",
    )

    axes[2].fill_between(t_sec, 0, pct, color=COL_OPS, alpha=0.25, linewidth=0)
    axes[2].plot(t_sec, pct, lw=1.0, color=COL_OPS)
    axes[2].set_ylabel("% of dense ops\n(lower is better)")
    axes[2].set_xlabel("time (s)")
    axes[2].set_ylim(0, 105)
    axes[2].set_xlim(0, t_sec[-1])

    takeaway(
        fig,
        "Silence costs almost nothing. Ops climb again only when speech or noise shows up.",
        y=-0.01,
    )
    save(fig, "fig1b_headline_audio.png")

    _raster(
        masks,
        sample_hz=100.0,
        title=(
            "Which hidden units update on the audio stream\n"
            f"black = updated that frame   θ_x={fmt_theta(tx)}, θ_h={fmt_theta(th)}"
        ),
        takeaway_text=(
            "Updates bunch up in speech and noise. The white gaps are silence, and almost nothing moves there."
        ),
        out="fig5_neuron_raster_audio.png",
    )


# ---------------------------------------------------------------------------
# Fig 2 — Pareto (split: IMU / audio)
# ---------------------------------------------------------------------------
def _pareto_one(task: str, out: str, takeaway_text: str):
    rows = load_json("phase2_posthoc.json")
    p3 = load_json("phase3_summary.json")
    picks = load_json("phase3_operating_points.json")

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    sub = [r for r in rows if r["task"] == task]

    ax.scatter(
        [r["mac_ratio"] for r in sub],
        [r["acc"] for r in sub],
        c=COL_POSTHOC,
        s=36,
        alpha=0.55,
        edgecolors="white",
        linewidths=0.4,
        zorder=2,
        label="post-hoc Δ (freeze dense, sweep θ)",
    )

    d0 = picks[task]["dense_theta0"]
    dense_acc = d0["dense_test_acc"]
    ax.scatter(
        [1.0],
        [dense_acc],
        c=COL_DENSE,
        s=180,
        marker="*",
        zorder=6,
        label="dense nn.GRU (full ops)",
    )

    b = picks[task]["best_1pct"]
    ax.scatter(
        [b["mac_ratio"]],
        [b["acc"]],
        facecolors="none",
        edgecolors=COL_DELTA,
        s=220,
        linewidths=2.2,
        zorder=5,
        label="best ≤1% drop (post-hoc)",
    )

    first_d = first_p = True
    for rec in p3["delta_ft"]:
        if not rec["name"].startswith(task):
            continue
        ax.scatter(
            [rec["test"]["mac_ratio"]],
            [rec["test"]["acc"]],
            c=COL_DELTA,
            s=70,
            marker="D",
            zorder=5,
            edgecolors="white",
            linewidths=0.5,
            label="delta fine-tune (train under Δ)" if first_d else None,
        )
        first_d = False
    for rec in p3["prune"]:
        if not rec["name"].startswith(task):
            continue
        ax.scatter(
            [rec["test"]["mac_ratio"]],
            [rec["test"]["acc"]],
            c=COL_PRUNE,
            s=80,
            marker="X",
            zorder=5,
            label="static magnitude prune" if first_p else None,
        )
        first_p = False

    ax.axhline(
        dense_acc - 0.01,
        color=C["gray"],
        ls="--",
        lw=1.1,
        zorder=1,
        label="1% below dense accuracy",
    )

    ax.set_xlabel("ops / dense ops  (lower is better)\n1.0 = every multiply. 0.0 = all skipped.")
    ax.set_ylabel("test accuracy  (higher is better)")
    task_name = (
        "HAPT waist IMU, activity classification"
        if task == "imu"
        else "Speech Commands keyword clips"
    )
    ax.set_title(
        f"{task_name}: accuracy against compute\n"
        "Γ = share of GRU ops skipped. mac_ratio = 1 − Γ.",
        pad=12,
    )
    ax.set_xlim(-0.04, 1.08)
    # leave headroom so markers near top aren't clipped
    ys = [r["acc"] for r in sub] + [dense_acc]
    for rec in p3["delta_ft"] + p3["prune"]:
        if rec["name"].startswith(task):
            ys.append(rec["test"]["acc"])
    y0, y1 = min(ys), max(ys)
    pad = max(0.04, 0.12 * (y1 - y0))
    ax.set_ylim(max(0, y0 - pad), min(1.0, y1 + pad))

    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, frameon=False)
    takeaway(fig, takeaway_text, y=-0.02)
    save(fig, out)


def fig_pareto():
    _pareto_one(
        "imu",
        "fig2a_pareto_imu.png",
        "At the same low compute budget, delta fine-tune holds accuracy. Static pruning falls apart first.",
    )
    _pareto_one(
        "audio",
        "fig2b_pareto_audio.png",
        "Deltas stay accurate near ~12% ops. Prune to that average budget and you lose about 30 points.",
    )


# ---------------------------------------------------------------------------
# Fig 3 — θ heatmaps (split: accuracy / sparsity)
# ---------------------------------------------------------------------------
def _heatmap_pair(metric: str, cmap: str, cbar_label: str, out: str, takeaway_text: str, higher: str):
    rows = load_json("phase2_posthoc.json")
    picks = load_json("phase3_operating_points.json")

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.2), constrained_layout=False)
    fig.subplots_adjust(wspace=0.35, left=0.08, right=0.86, top=0.80, bottom=0.24)

    # Build both matrices first so the shared colorbar uses a common scale.
    mats = {}
    meta = {}
    for task in ("imu", "audio"):
        sub = [r for r in rows if r["task"] == task]
        txs = sorted(set(r["theta_x"] for r in sub))
        ths = sorted(set(r["theta_h"] for r in sub))
        mat = np.zeros((len(ths), len(txs)))
        for r in sub:
            i = ths.index(r["theta_h"])
            j = txs.index(r["theta_x"])
            mat[i, j] = r[metric]
        b = picks[task]["best_1pct"]
        mats[task] = mat
        meta[task] = (txs, ths, ths.index(b["theta_h"]), txs.index(b["theta_x"]))
    vmin = min(m.min() for m in mats.values())
    vmax = max(m.max() for m in mats.values())

    ims = []
    for ax, task in zip(axes, ("imu", "audio")):
        mat = mats[task]
        txs, ths, bi, bj = meta[task]
        im = ax.imshow(mat, origin="lower", aspect="equal", cmap=cmap, vmin=vmin, vmax=vmax)
        ims.append(im)
        ax.scatter(
            [bj],
            [bi],
            s=200,
            facecolors="none",
            edgecolors="white",
            linewidths=2.2,
            zorder=5,
        )
        ax.scatter([bj], [bi], s=50, c="white", marker="+", linewidths=1.6, zorder=6)
        ax.set_xticks(range(len(txs)))
        ax.set_yticks(range(len(ths)))
        ax.set_xticklabels([fmt_theta(t) for t in txs], rotation=0, ha="center", fontsize=9)
        ax.set_yticklabels([fmt_theta(t) for t in ths], fontsize=9)
        ax.tick_params(axis="x", pad=2)
        ax.set_xlabel(r"$\theta_x$  (input change)", labelpad=10)
        ax.set_ylabel(r"$\theta_h$  (hidden change)", labelpad=8)
        label = "IMU (motion)" if task == "imu" else "Audio (speech)"
        ax.set_title(label, pad=10)
        ax.grid(False)

    # one shared colorbar — less clutter than two
    cax = fig.add_axes([0.90, 0.22, 0.02, 0.55])
    cbar = fig.colorbar(ims[0], cax=cax)
    cbar.set_label(cbar_label)

    fig.suptitle(
        f"θ grid on the full test set: {higher}\n"
        r"white ring = best point within 1% of dense. $\theta$ = smallest |change| that still propagates.",
        fontsize=13,
        y=0.97,
    )
    fig.text(
        0.5,
        0.08,
        "One cell per (θ_x, θ_h). Bigger θ skips more work and approximates harder.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    takeaway(fig, takeaway_text, y=0.01)
    save(fig, out)


def fig_heatmaps():
    _heatmap_pair(
        metric="acc",
        cmap="viridis",
        cbar_label="test accuracy\n(higher is better)",
        out="fig3a_theta_accuracy.png",
        takeaway_text=(
            "Accuracy holds across a wide mid band of thresholds. Only a very large θ_h really tanks it."
        ),
        higher="test accuracy (higher is better)",
    )
    _heatmap_pair(
        metric="gamma",
        cmap="YlOrBr",
        cbar_label="Γ = ops skipped\n(higher is better)",
        out="fig3b_theta_sparsity.png",
        takeaway_text=(
            "Sparsity mostly tracks θ_h. The ring is where high Γ still clears the ≤1% accuracy bar."
        ),
        higher="temporal sparsity Γ (higher is better)",
    )


# ---------------------------------------------------------------------------
# Fig 4 — sparsity by class (split)
# ---------------------------------------------------------------------------
def fig_sparsity_bars():
    p3 = load_json("phase3_summary.json")

    # IMU — horizontal bars for readable full activity names
    imu = p3["signal"]["imu"]
    order = [
        "LAYING",
        "SITTING",
        "STANDING",
        "WALKING_UPSTAIRS",
        "WALKING",
        "WALKING_DOWNSTAIRS",
    ]
    names = [n for n in order if n in imu]
    gammas = [imu[n]["gamma"] for n in names]
    labels = [
        n.replace("WALKING_UPSTAIRS", "walking upstairs")
        .replace("WALKING_DOWNSTAIRS", "walking downstairs")
        .replace("WALKING", "walking")
        .replace("LAYING", "lying")
        .replace("SITTING", "sitting")
        .replace("STANDING", "standing")
        for n in names
    ]
    colors = [C["green"] if g >= 0.9 else C["vermillion"] for g in gammas]

    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    fig.subplots_adjust(right=0.78, left=0.22, top=0.86, bottom=0.16)
    y = np.arange(len(names))
    bars = ax.barh(y, gammas, color=colors, height=0.65, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(
        "Γ = fraction of GRU ops skipped  (higher is better)\n"
        "GRU = gated recurrent unit"
    )
    ax.set_xlim(0, 1.15)
    ax.set_title(
        "IMU sparsity by activity\nthresholds chosen for ≤1% accuracy drop",
        pad=12,
    )
    for bar, g in zip(bars, gammas):
        ax.text(g + 0.025, bar.get_y() + bar.get_height() / 2, f"{g:.3f}", va="center", fontsize=10)
    ax.legend(
        handles=[
            Patch(facecolor=C["green"], label="posture (mostly still)"),
            Patch(facecolor=C["vermillion"], label="walking"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
        frameon=False,
    )
    takeaway(
        fig,
        "Sitting, standing, and lying skip ~96–98% of ops. Walking still skips about 60%.",
        y=-0.02,
    )
    save(fig, "fig4a_sparsity_imu.png")

    # Audio
    au = p3["signal"]["audio"]
    names = ["silence", "noise", "speech"]
    gammas = [au[n]["gamma"] for n in names]
    colors = [TAG_COLORS[0], TAG_COLORS[1], TAG_COLORS[2]]

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x = np.arange(len(names))
    bars = ax.bar(x, gammas, color=colors, width=0.55, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Γ = fraction of GRU ops skipped  (higher is better)")
    ax.set_ylim(0, 1.12)
    ax.set_title(
        "Audio sparsity by frame type\n"
        "≤1% thresholds, on a synthetic silence / noise / speech mix",
        pad=12,
    )
    for bar, g in zip(bars, gammas):
        ax.text(bar.get_x() + bar.get_width() / 2, g + 0.02, f"{g:.3f}", ha="center", fontsize=10)
    takeaway(
        fig,
        "Silence is basically free (Γ≈1.0). Speech and noise still skip about 89%.",
        y=-0.03,
    )
    save(fig, "fig4b_sparsity_audio.png")


# ---------------------------------------------------------------------------
# Fig 6 — C microbenchmark
# ---------------------------------------------------------------------------
def fig_c_bench():
    csv = ROOT / "results" / "c_bench.csv"
    if not csv.exists():
        return
    lines = csv.read_text().strip().splitlines()
    data_lines = [ln for ln in lines if ln[0].isdigit() or ln.startswith("0.")]
    data = np.loadtxt(data_lines, delimiter=",")
    # drop pathological ultra-sparse timing (sub-ns noise) — same filter as before
    data = data[data[:, 0] <= 0.95]

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    fig.subplots_adjust(right=0.72, top=0.86, bottom=0.18)
    ax.plot(
        data[:, 0],
        data[:, 3],
        "o-",
        color=COL_DELTA,
        lw=2.0,
        ms=9,
        label="wall-time speedup\n(dense time / sparse time)",
    )
    ax.axhline(1.0, color=C["gray"], ls="--", lw=1.2, label="break-even (1×)")

    cross = None
    for i in range(len(data)):
        if data[i, 0] >= 0.4 and data[i, 3] >= 1.0:
            cross = data[i, 0]
            break
    if cross is not None:
        ax.annotate(
            f"beats 1× near\nsparsity {cross:.2f}",
            xy=(cross, 1.0),
            xytext=(0.62, 4.2),
            fontsize=10,
            color=C["blue"],
            arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.0),
            ha="left",
        )

    ax.set_xlabel(
        "sparsity = fraction of zeros in Δ  (higher is better for skipping)\n"
        "Δ = activation change. Zeros mean those weight columns never get fetched."
    )
    ax.set_ylabel("speedup vs dense matvec  (higher is better)")
    ax.set_title(
        "C microbench: skip empty columns in a matrix–vector multiply\n"
        "64×64, one GRU gate. Not a full network. Not joules.",
        pad=12,
    )
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(0, min(14, data[:, 3].max() * 1.15))
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, frameon=False)
    takeaway(
        fig,
        "On this CPU, column skipping pays once ~50% of Δ is zero. At 90% zeros you get about 6×.",
        y=-0.02,
    )
    save(fig, "fig6_c_speedup.png")


# ---------------------------------------------------------------------------
# Fig 7 — CPU latency (split; grouped bars — clearer than overlapping lines)
# ---------------------------------------------------------------------------
def _latency_one(task: str, out: str, takeaway_text: str):
    blob = load_json("latency_cpu.json")
    rows = [r for r in blob["rows"] if r["task"] == task and r["hidden"] == 64]
    if not rows:
        return

    # Stable display order; put Γ inside tick label (no floating text under ticks)
    tag_order = ["theta0", "mid", "best1pct", "th01", "th03"]
    tag_short = {
        "theta0": "θ=0",
        "mid": "mid sparsity",
        "best1pct": "best ≤1%",
        "th01": "θ_h=0.1",
        "th03": "θ_h=0.3",
    }
    by_tag = {r["tag"]: r for r in rows if "tag" in r}
    tags = [t for t in tag_order if t in by_tag]
    if not tags:
        rows = sorted(rows, key=lambda r: r["analytic_gamma"])
        tags = [f"p{i}" for i in range(len(rows))]
        by_tag = {tags[i]: rows[i] for i in range(len(rows))}
        tag_short = {t: f"pt {i}" for i, t in enumerate(tags)}

    dense = [by_tag[t]["dense_nn_gru"]["median_ms"] for t in tags]
    delta = [by_tag[t]["delta"]["median_ms"] for t in tags]
    delta_p95 = [by_tag[t]["delta"]["p95_ms"] for t in tags]
    gammas = [by_tag[t]["analytic_gamma"] for t in tags]
    tick_labels = [f"{tag_short[t]}\nΓ≈{g:.2f}" for t, g in zip(tags, gammas)]

    x = np.arange(len(tags))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.0, 6.4))
    fig.subplots_adjust(right=0.74, top=0.84, bottom=0.20, left=0.10)
    ax.bar(x - w / 2, dense, w, color=COL_DENSE, label="dense nn.GRU (median)")
    ax.bar(x + w / 2, delta, w, color=COL_DELTA, label="DeltaGRU (median)")
    ax.vlines(x + w / 2, delta, delta_p95, color=COL_DELTA, lw=1.4, zorder=3)
    ax.scatter(
        x + w / 2,
        delta_p95,
        marker="_",
        s=90,
        color=COL_DELTA,
        zorder=4,
        label="DeltaGRU p95",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("latency per sequence (ms)  (lower is better)")
    task_name = "IMU" if task == "imu" else "Audio"
    ax.set_title(
        f"{task_name}, hidden=64: end-to-end PyTorch CPU latency\n"
        f"batch=1, threads={blob.get('torch_threads', '?')}. "
        "Γ here is analytic ops skipped, not wall-clock and not joules.",
        pad=12,
    )
    ax.set_ylim(0, max(delta_p95) * 1.22)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, frameon=False)
    takeaway(fig, takeaway_text, y=-0.02)
    save(fig, out)


def fig_latency():
    path = ROOT / "results" / "latency_cpu.json"
    if not path.exists():
        return
    _latency_one(
        "imu",
        "fig7a_latency_imu.png",
        "Skipping MACs on paper does not buy milliseconds here. This Python DeltaGRU is still "
        "~5–8× slower than fused nn.GRU because it keeps running dense matmuls.",
    )
    _latency_one(
        "audio",
        "fig7b_latency_audio.png",
        "Same on audio. Bookkeeping eats the gain. You need a sparse kernel or an accelerator "
        "before analytic Γ shows up in wall time.",
    )


def _remove_obsolete():
    """Drop superseded combined PNGs so docs don't point at stale cluttered files."""
    for name in (
        "fig2_pareto.png",
        "fig3_theta_heatmaps.png",
        "fig4_sparsity_by_class.png",
        "fig7_latency_cpu.png",
    ):
        p = FIGS / name
        if p.exists():
            p.unlink()
            print("removed obsolete", p)


def main():
    seed_all(42)
    fig_headline_imu()
    fig_headline_audio()
    fig_pareto()
    fig_heatmaps()
    fig_sparsity_bars()
    fig_c_bench()
    fig_latency()
    _remove_obsolete()
    print("FIGURES DONE")


if __name__ == "__main__":
    main()
