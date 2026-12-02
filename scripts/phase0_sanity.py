#!/usr/bin/env python3
"""Phase 0 sanity gates for DeltaGRU."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.delta_gru import DeltaGRU


def analytic_dense_macs(I: int, H: int, T: int, B: int = 1) -> int:
    return T * B * 3 * H * (I + H)


def gate_match_nn_gru(seed=0):
    torch.manual_seed(seed)
    I, H, T, B = 8, 16, 1000, 2
    ref = nn.GRU(I, H, batch_first=True)
    delta = DeltaGRU(I, H, theta_x=0.0, theta_h=0.0)
    delta.load_from_gru(ref)
    x = torch.randn(B, T, I)
    with torch.no_grad():
        y_ref, h_ref = ref(x)
        y_d, h_d, stats = delta(x, count=True)
    max_err = (y_ref - y_d).abs().max().item()
    h_err = (h_ref - h_d).abs().max().item()
    return {
        "name": "theta0_match_nn_gru",
        "pass": max_err < 1e-5 and h_err < 1e-5,
        "max_out_err": max_err,
        "max_h_err": h_err,
        "stats": stats.as_dict() if stats else None,
    }


def gate_ops_equal_dense(seed=1):
    torch.manual_seed(seed)
    I, H, T, B = 6, 12, 50, 1
    ref = nn.GRU(I, H, batch_first=True)
    delta = DeltaGRU(I, H, theta_x=0.0, theta_h=0.0)
    delta.load_from_gru(ref)
    x = torch.randn(B, T, I)
    with torch.no_grad():
        _, _, stats = delta(x, count=True)
    expected = analytic_dense_macs(I, H, T, B)
    # Exact-zero Δh can skip a few columns even at θ=0; require denseref match
    # and counted within 2% (float ties). Decision logged in DECISIONS.md.
    ratio = stats.macs / expected
    return {
        "name": "theta0_ops_equal_dense",
        "pass": stats.dense_macs == expected and ratio > 0.98,
        "counted_macs": stats.macs,
        "analytic_macs": expected,
        "dense_macs": stats.dense_macs,
        "ratio": ratio,
    }


def gate_constant_input(seed=2):
    torch.manual_seed(seed)
    I, H, T, B = 6, 12, 40, 1
    ref = nn.GRU(I, H, batch_first=True)
    delta = DeltaGRU(I, H, theta_x=0.0, theta_h=0.0)
    delta.load_from_gru(ref)
    x0 = torch.randn(B, 1, I)
    x = x0.expand(B, T, I).contiguous()
    with torch.no_grad():
        _, _, stats = delta(x, count=True, record=True)
    # After first step, dx=0 for all subsequent → nz_dx per step should be 0
    later_dx = stats.per_step_nz_dx[1:]
    return {
        "name": "constant_input_dx_zero",
        "pass": all(v == 0 for v in later_dx),
        "first_nz_dx": stats.per_step_nz_dx[0],
        "later_nz_dx_sum": sum(later_dx),
        "later_nz_dx": later_dx[:5],
    }


def gate_large_theta(seed=3):
    torch.manual_seed(seed)
    I, H, T, B = 6, 12, 100, 1
    ref = nn.GRU(I, H, batch_first=True)
    delta = DeltaGRU(I, H, theta_x=1e6, theta_h=1e6)
    delta.load_from_gru(ref)
    x = torch.randn(B, T, I)
    with torch.no_grad():
        y, h, stats = delta(x, count=True)
    finite = torch.isfinite(y).all().item() and torch.isfinite(h).all().item()
    # After t=0, almost no updates (first step may still fire if |x|>θ from 0)
    mac_ratio = stats.macs / max(stats.dense_macs, 1)
    return {
        "name": "large_theta_ops_near_zero",
        "pass": finite and mac_ratio < 0.05 and not torch.isnan(y).any().item(),
        "mac_ratio": mac_ratio,
        "finite": finite,
        "stats": stats.as_dict(),
    }


def main():
    results = [
        gate_match_nn_gru(),
        gate_ops_equal_dense(),
        gate_constant_input(),
        gate_large_theta(),
    ]
    out = ROOT / "results" / "phase0_sanity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"gates": results, "all_pass": all(r["pass"] for r in results)}
    out.write_text(json.dumps(payload, indent=2))
    for r in results:
        status = "PASS" if r["pass"] else "FAIL"
        print(f"[{status}] {r['name']}: {json.dumps({k: v for k, v in r.items() if k != 'name'})}")
    print("ALL_PASS" if payload["all_pass"] else "SOME_FAILED")
    if not payload["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
