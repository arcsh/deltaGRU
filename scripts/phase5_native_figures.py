#!/usr/bin/env python3
"""Phase 5: native latency / crossover / speedup figures.

Same design rules as phase4_figures.py:
  - Okabe–Ito palette; legends outside axes
  - overcrowded multi-panels split into separate PNGs
  - axis notes "(higher/lower is better)"; plain-English takeaway
  - PNG @ 300 DPI; never alter experimental numbers
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures"
RES = ROOT / "results"
DPI = 300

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

COL_NN = C["black"]
COL_PYTHON = C["gray"]
COL_DENSE = C["blue"]
COL_SPARSE = C["vermillion"]
COL_AUTO = C["orange"]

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
    fig.text(0.5, y, text, ha="center", va="top", fontsize=10, color="#333333", wrap=True)


def _load():
    return json.loads((RES / "latency_native.json").read_text())


def _tag_label(tag: str) -> str:
    return {
        "theta0": "θ=0",
        "mid": "mid sparsity",
        "best1pct": "best ≤1%",
    }.get(tag, tag)


def _crossover_gamma(sweep: list[dict]) -> float | None:
    """Lowest Γ in sweep where sparse beats native dense (sparse_vs_dense ≥ 1)."""
    hits = [r for r in sweep if r["sparse_vs_dense"] >= 1.0]
    if not hits:
        return None
    return min(r["actual_gamma"] for r in hits)


# ---------------------------------------------------------------------------
# Fig 8 — native end-to-end latency (split IMU / audio, H=64)
# ---------------------------------------------------------------------------
def _latency_one(task: str, out: str, takeaway_text: str) -> None:
    data = _load()
    rows = [
        r
        for r in data["rows"]
        if r["task"] == task and r["H"] == 64 and r["tag"] in ("theta0", "mid", "best1pct")
    ]
    order = {"theta0": 0, "mid": 1, "best1pct": 2}
    rows = sorted(rows, key=lambda r: order[r["tag"]])

    labels = [f"{_tag_label(r['tag'])}\nΓ≈{r['analytic_gamma']:.2f}" for r in rows]
    x = np.arange(len(rows))
    w = 0.16
    series = [
        ("dense nn.GRU (median)", [r["nn_gru"]["median_ms"] for r in rows], COL_NN),
        ("Python Δ (median)", [r["python_delta"]["median_ms"] for r in rows], COL_PYTHON),
        ("native dense Δ", [r["native_dense"]["median_ms"] for r in rows], COL_DENSE),
        ("native sparse Δ", [r["native_sparse"]["median_ms"] for r in rows], COL_SPARSE),
        ("native auto", [r["native_auto"]["median_ms"] for r in rows], COL_AUTO),
    ]

    fig, ax = plt.subplots(figsize=(11.0, 6.4))
    fig.subplots_adjust(right=0.74, top=0.84, bottom=0.20, left=0.10)
    for i, (name, vals, color) in enumerate(series):
        ax.bar(x + (i - 2) * w, vals, width=w, label=name, color=color, edgecolor="white", linewidth=0.4)

    nn0 = rows[0]["nn_gru"]["median_ms"]
    ax.axhline(nn0, color=COL_NN, ls=":", lw=1.0, alpha=0.55, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("latency per sequence (ms)  (lower is better)")
    task_name = "IMU" if task == "imu" else "Audio"
    ax.set_title(
        f"{task_name}, hidden=64: end-to-end native vs PyTorch latency\n"
        f"batch=1, threads={data.get('torch_threads', 1)}, Apple Silicon. "
        "Γ = analytic ops skipped, not joules.",
        pad=12,
    )
    ymax = max(r["python_delta"]["median_ms"] for r in rows)
    ax.set_ylim(0, ymax * 1.18)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, frameon=False)
    takeaway(fig, takeaway_text, y=-0.02)
    save(fig, out)


def fig8_latency() -> None:
    _latency_one(
        "imu",
        "fig8a_native_latency_imu.png",
        "Native sparse at best ≤1% is ~16× faster than nn.GRU here. "
        "Python Δ stays ~5–8× slower — fig7 story unchanged.",
    )
    _latency_one(
        "audio",
        "fig8b_native_latency_audio.png",
        "Same pattern on audio: native sparse ~15× vs nn.GRU at best ≤1%. "
        "Dense Accelerate path already beats fused nn.GRU; sparsity adds more.",
    )


# ---------------------------------------------------------------------------
# Fig 9 — sparsity crossover (split IMU / audio)
# ---------------------------------------------------------------------------
def _crossover_task(task: str, out: str, takeaway_text: str) -> None:
    data = _load()
    keys = [(f"{task}_h64", "H=64"), (f"{task}_h128", "H=128")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), sharey=False)
    fig.subplots_adjust(right=0.78, top=0.82, bottom=0.18, left=0.08, wspace=0.28)

    for ax, (key, hlab) in zip(axes, keys):
        block = data["crossovers"][key]
        sweep = sorted(block["synthetic_sweep"], key=lambda r: r["actual_gamma"])
        g = [r["actual_gamma"] for r in sweep]
        ax.plot(g, [r["nn_gru_ms"] for r in sweep], "^-", color=COL_NN, ms=7, label="dense nn.GRU")
        ax.plot(
            g,
            [r["native_dense_ms"] for r in sweep],
            "o-",
            color=COL_DENSE,
            ms=7,
            label="native dense Δ",
        )
        ax.plot(
            g,
            [r["native_sparse_ms"] for r in sweep],
            "s-",
            color=COL_SPARSE,
            ms=7,
            label="native sparse Δ",
        )
        ax.plot(
            g,
            [r["native_auto_ms"] for r in sweep],
            "x--",
            color=COL_AUTO,
            ms=7,
            label="native auto",
        )

        cross = _crossover_gamma(sweep)
        always = all(r["sparse_vs_dense"] >= 1.0 for r in sweep)
        never = all(r["sparse_vs_dense"] < 1.0 for r in sweep)
        if always:
            subtitle = f"{hlab}\nsparse faster across this sweep"
        elif never:
            subtitle = f"{hlab}\ndense faster across this sweep"
        elif cross is not None:
            ax.axvline(cross, color=COL_SPARSE, ls=":", lw=1.2, alpha=0.85)
            subtitle = f"{hlab}\nsparse beats dense for Γ>~{cross:.2f}"
        else:
            subtitle = hlab

        ax.set_title(subtitle, pad=10)
        ax.set_xlabel("analytic temporal sparsity Γ  (higher = more skipped)")
        ax.set_ylabel("median latency (ms)  (lower is better)")

    task_name = "IMU" if task == "imu" else "Audio"
    fig.suptitle(
        f"{task_name}: sparsity crossover (synthetic input-keep sweep)\n"
        "Same weights; Γ forced via keep fraction. Not joules.",
        y=0.98,
        fontsize=14,
    )
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), borderaxespad=0, frameon=False)
    takeaway(fig, takeaway_text, y=-0.02)
    save(fig, out)


def fig9_crossover() -> None:
    _crossover_task(
        "imu",
        "fig9a_crossover_imu.png",
        "H=64 sparse wins across the sweep. H=128 needs nontrivial Γ "
        "(~0.5) before sparse beats native dense — use MODE_AUTO.",
    )
    _crossover_task(
        "audio",
        "fig9b_crossover_audio.png",
        "Audio H=64 sparse wins in-range. H=128 crosses near Γ≈0.35 — "
        "same qualitative story as IMU.",
    )


# ---------------------------------------------------------------------------
# Fig 10 — speedup at research best ≤1% θ
# ---------------------------------------------------------------------------
def fig10_speedup() -> None:
    data = _load()
    rows = [r for r in data["rows"] if r["tag"] == "best1pct"]
    # stable task/H order
    rows = sorted(rows, key=lambda r: (0 if r["task"] == "imu" else 1, r["H"]))

    labels = [
        f"{r['task'].upper()} H={r['H']}\nΓ≈{r['analytic_gamma']:.2f}" for r in rows
    ]
    x = np.arange(len(rows))
    sp_nn = [r["speedup_native_sparse_vs_nn"] for r in rows]
    sp_nd = [r["speedup_native_sparse_vs_native_dense"] for r in rows]
    sp_v02 = [r["speedup_vs_v020_sparse"] for r in rows]

    w = 0.26
    fig, ax = plt.subplots(figsize=(11.0, 6.4))
    fig.subplots_adjust(right=0.74, top=0.84, bottom=0.18, left=0.10)
    ax.bar(x - w, sp_nn, w, color=COL_NN, label="vs dense nn.GRU", edgecolor="white", linewidth=0.4)
    ax.bar(x, sp_nd, w, color=COL_SPARSE, label="vs native dense Δ", edgecolor="white", linewidth=0.4)
    ax.bar(x + w, sp_v02, w, color=COL_AUTO, label="vs v0.2.0 sparse", edgecolor="white", linewidth=0.4)
    ax.axhline(1.0, color=C["gray"], ls="--", lw=1.2, label="break-even (1×)")

    for i, (a, b, c) in enumerate(zip(sp_nn, sp_nd, sp_v02)):
        ax.text(i - w, a + 0.25, f"{a:.1f}×", ha="center", va="bottom", fontsize=9)
        ax.text(i, b + 0.25, f"{b:.1f}×", ha="center", va="bottom", fontsize=9)
        ax.text(i + w, c + 0.25, f"{c:.2f}×", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("speedup  (higher is better)")
    ax.set_title(
        "Native sparse DeltaGRU @ research best ≤1% θ\n"
        "v0.3 session EXACT, batch=1, Apple Silicon CPU. Not joules.",
        pad=12,
    )
    ax.set_ylim(0, max(sp_nn) * 1.22)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, frameon=False)
    takeaway(
        fig,
        "Headline: IMU H=64 ≈16.5× vs nn.GRU, ≈1.8× vs the frozen v0.2.0 sparse kernel.",
        y=-0.02,
    )
    save(fig, "fig10_speedup_best1pct.png")


def _remove_obsolete() -> None:
    for name in ("fig8_native_latency_h64.png", "fig9_crossover.png"):
        p = FIGS / name
        if p.exists():
            p.unlink()
            print("removed obsolete", p)


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    if not (RES / "latency_native.json").exists():
        raise SystemExit("missing results/latency_native.json — run bench first")
    fig8_latency()
    fig9_crossover()
    fig10_speedup()
    _remove_obsolete()
    print("FIGURES DONE (fig8–fig10)")


if __name__ == "__main__":
    main()
