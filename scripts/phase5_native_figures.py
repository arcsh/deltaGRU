#!/usr/bin/env python3
"""Publication figures for native DeltaGRU latency / crossover."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIG = ROOT / "figures"
RES = ROOT / "results"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _load():
    return json.loads((RES / "latency_native.json").read_text())


def fig8_latency_bars():
    data = _load()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, task in zip(axes, ("imu", "audio")):
        rows = [r for r in data["rows"] if r["task"] == task and r["H"] == 64 and r["tag"] in ("theta0", "mid", "best1pct")]
        order = {"theta0": 0, "mid": 1, "best1pct": 2}
        rows = sorted(rows, key=lambda r: order[r["tag"]])
        labels = []
        for r in rows:
            g = r["analytic_gamma"]
            labels.append(f"{r['tag']}\nΓ={g:.2f}")
        x = np.arange(len(rows))
        w = 0.18
        series = [
            ("nn.GRU", [r["nn_gru"]["median_ms"] for r in rows], "#333333"),
            ("Python Δ", [r["python_delta"]["median_ms"] for r in rows], "#a0a0a0"),
            ("native dense Δ", [r["native_dense"]["median_ms"] for r in rows], "#2a6f97"),
            ("native sparse Δ", [r["native_sparse"]["median_ms"] for r in rows], "#c1121f"),
            ("native auto", [r["native_auto"]["median_ms"] for r in rows], "#f4a261"),
        ]
        for i, (name, vals, c) in enumerate(series):
            ax.bar(x + (i - 2) * w, vals, width=w, label=name, color=c)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Median latency (ms)  — lower better")
        ax.set_title(f"{task.upper()} H=64, batch=1, T≈{rows[0]['T']}")
        ax.axhline(rows[0]["nn_gru"]["median_ms"], color="#333", ls=":", lw=0.8, alpha=0.5)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.set_ylim(0, max(r["python_delta"]["median_ms"] for r in rows) * 1.15)
    fig.suptitle("End-to-end sequence latency (Apple Silicon CPU)", y=1.02)
    fig.savefig(FIG / "fig8_native_latency_h64.png")
    plt.close(fig)


def fig9_crossover():
    data = _load()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=False)
    keys = [("imu_h64", "IMU H=64"), ("imu_h128", "IMU H=128"), ("audio_h64", "Audio H=64"), ("audio_h128", "Audio H=128")]
    for ax, (key, title) in zip(axes.ravel(), keys):
        block = data["crossovers"][key]
        sweep = block["synthetic_sweep"]
        g = [r["actual_gamma"] for r in sweep]
        ax.plot(g, [r["native_dense_ms"] for r in sweep], "o-", color="#2a6f97", label="native dense Δ")
        ax.plot(g, [r["native_sparse_ms"] for r in sweep], "s-", color="#c1121f", label="native sparse Δ")
        ax.plot(g, [r["nn_gru_ms"] for r in sweep], "^-", color="#333333", label="nn.GRU", alpha=0.8)
        ax.plot(g, [r["native_auto_ms"] for r in sweep], "x--", color="#f4a261", label="native auto")
        cross = block.get("sparse_beats_native_dense_synthetic")
        if cross and "gamma" in cross:
            ax.axvline(cross["gamma"], color="#c1121f", ls=":", alpha=0.7)
            note = cross.get("note", "")
            ax.set_title(f"{title}\nvs dense: Γ≳{cross['gamma']:.2f} ({note})", fontsize=10)
        else:
            ax.set_title(title, fontsize=10)
        ax.set_xlabel("Analytic temporal sparsity Γ  — higher = more skipped")
        ax.set_ylabel("Median latency (ms)  — lower better")
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Sparsity crossover (synthetic input-keep sweep)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG / "fig9_crossover.png")
    plt.close(fig)


def fig10_speedup():
    data = _load()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rows = [r for r in data["rows"] if r["tag"] == "best1pct"]
    labels = [f"{r['task']} H={r['H']}\nΓ={r['analytic_gamma']:.2f}" for r in rows]
    x = np.arange(len(rows))
    sp_nn = [r["speedup_native_sparse_vs_nn"] for r in rows]
    sp_nd = [r["speedup_native_sparse_vs_native_dense"] for r in rows]
    ax.bar(x - 0.2, sp_nn, 0.4, label="vs nn.GRU", color="#333")
    ax.bar(x + 0.2, sp_nd, 0.4, label="vs native dense Δ", color="#c1121f")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Speedup  — higher better")
    ax.set_title("Native sparse DeltaGRU @ research best≤1% θ")
    ax.legend(frameon=False)
    for i, (a, b) in enumerate(zip(sp_nn, sp_nd)):
        ax.text(i - 0.2, a + 0.1, f"{a:.1f}×", ha="center", fontsize=8)
        ax.text(i + 0.2, b + 0.1, f"{b:.1f}×", ha="center", fontsize=8)
    fig.savefig(FIG / "fig10_speedup_best1pct.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    fig8_latency_bars()
    fig9_crossover()
    fig10_speedup()
    print("Wrote fig8–fig10")


if __name__ == "__main__":
    main()
