"""Correctness: native DeltaGRU vs Python reference. Run: python -m pytest tests/ -q
or: python tests/test_native_delta.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.delta_gru import DeltaGRU
from src.native_delta import (
    GATE_APPROX,
    GATE_EXACT,
    MODE_AUTO,
    MODE_DENSE,
    MODE_SPARSE,
    DeltaGRUNativeSession,
    NativeDeltaGRU,
    ensure_lib,
    native_delta_forward,
    native_dense_forward,
    weights_from_gru,
)


def _max_abs(a, b):
    return float(np.max(np.abs(a - b)))


def test_build():
    p = ensure_lib()
    assert p.exists()


def test_theta0_matches_nn_gru():
    torch.manual_seed(0)
    I, H, T = 6, 64, 32
    gru = torch.nn.GRU(I, H, batch_first=True)
    x = torch.randn(1, T, I)
    with torch.no_grad():
        y_ref, h_ref = gru(x)
    W_ih, W_hh, b_ih, b_hh = weights_from_gru(gru)
    out, h_n = native_dense_forward(x.numpy(), W_ih, W_hh, b_ih, b_hh)
    assert _max_abs(out, y_ref[0].numpy()) < 2e-5
    assert _max_abs(h_n, h_ref[0, 0].numpy()) < 2e-5

    for mode in (MODE_DENSE, MODE_SPARSE, MODE_AUTO):
        out_d, h_d, _ = native_delta_forward(
            x.numpy(), W_ih, W_hh, b_ih, b_hh, 0.0, 0.0, mode=mode
        )
        assert _max_abs(out_d, y_ref[0].numpy()) < 2e-5, mode
        assert _max_abs(h_d, h_ref[0, 0].numpy()) < 2e-5, mode


def test_theta0_matches_python_delta():
    torch.manual_seed(1)
    I, H, T = 40, 64, 48
    ref = DeltaGRU(I, H, theta_x=0.0, theta_h=0.0)
    x = torch.randn(1, T, I)
    with torch.no_grad():
        y_ref, h_ref, _ = ref(x)
    nat = NativeDeltaGRU(I, H, 0.0, 0.0, mode=MODE_SPARSE)
    nat.weight_ih.data.copy_(ref.cell.weight_ih)
    nat.weight_hh.data.copy_(ref.cell.weight_hh)
    nat.bias_ih.data.copy_(ref.cell.bias_ih)
    nat.bias_hh.data.copy_(ref.cell.bias_hh)
    with torch.no_grad():
        y_n, h_n = nat(x)
    assert _max_abs(y_n.numpy(), y_ref.numpy()) < 2e-5
    assert _max_abs(h_n.numpy(), h_ref.numpy()) < 2e-5


def test_thresholds_match_python():
    torch.manual_seed(2)
    I, H, T = 6, 32, 64
    thetas = [(0.0, 0.0), (0.1, 0.1), (0.3, 0.05), (1.0, 0.1), (10.0, 10.0)]
    x = torch.randn(1, T, I)
    ref = DeltaGRU(I, H)
    for tx, th in thetas:
        ref.set_theta(tx, th)
        with torch.no_grad():
            y_ref, h_ref, _ = ref(x)
        for mode in (MODE_DENSE, MODE_SPARSE, MODE_AUTO):
            nat = NativeDeltaGRU(I, H, tx, th, mode=mode)
            nat.weight_ih.data.copy_(ref.cell.weight_ih)
            nat.weight_hh.data.copy_(ref.cell.weight_hh)
            nat.bias_ih.data.copy_(ref.cell.bias_ih)
            nat.bias_hh.data.copy_(ref.cell.bias_hh)
            with torch.no_grad():
                y_n, h_n = nat(x)
            err = _max_abs(y_n.numpy(), y_ref.numpy())
            assert err < 3e-5, f"θ=({tx},{th}) mode={mode} err={err}"


def test_edge_constant_input():
    torch.manual_seed(3)
    I, H, T = 6, 16, 40
    x = torch.ones(1, T, I) * 0.5
    ref = DeltaGRU(I, H, theta_x=0.01, theta_h=0.01)
    with torch.no_grad():
        y_ref, _, stats = ref(x, count=True)
    nat = NativeDeltaGRU(I, H, 0.01, 0.01, mode=MODE_SPARSE)
    nat.load_from_gru  # noqa — use weight copy
    nat.weight_ih.data.copy_(ref.cell.weight_ih)
    nat.weight_hh.data.copy_(ref.cell.weight_hh)
    nat.bias_ih.data.copy_(ref.cell.bias_ih)
    nat.bias_hh.data.copy_(ref.cell.bias_hh)
    with torch.no_grad():
        y_n, _, st = nat(x, count=True)
    assert _max_abs(y_n.numpy(), y_ref.numpy()) < 3e-5
    # after t=0, Δx should be ~0 → low nz_dx relative to dense
    assert st.nz_dx < I * T  # not all steps fire all features
    assert stats.gamma() > 0.5


def test_edge_all_active_and_none():
    torch.manual_seed(4)
    I, H, T = 8, 16, 20
    # rapidly changing → near-all active at θ=0
    x = torch.randn(1, T, I) * 10
    ref = DeltaGRU(I, H, theta_x=0.0, theta_h=0.0)
    with torch.no_grad():
        y_ref, _, _ = ref(x)
    nat = NativeDeltaGRU(I, H, theta_x=0.0, theta_h=0.0, mode=MODE_SPARSE)
    nat.weight_ih.data.copy_(ref.cell.weight_ih)
    nat.weight_hh.data.copy_(ref.cell.weight_hh)
    nat.bias_ih.data.copy_(ref.cell.bias_ih)
    nat.bias_hh.data.copy_(ref.cell.bias_hh)
    with torch.no_grad():
        y_n, _ = nat(x)
    assert _max_abs(y_n.numpy(), y_ref.numpy()) < 3e-5

    # huge θ → near-zero updates after init
    ref2 = DeltaGRU(I, H, theta_x=1e6, theta_h=1e6)
    ref2.cell.weight_ih.data.copy_(ref.cell.weight_ih)
    ref2.cell.weight_hh.data.copy_(ref.cell.weight_hh)
    ref2.cell.bias_ih.data.copy_(ref.cell.bias_ih)
    ref2.cell.bias_hh.data.copy_(ref.cell.bias_hh)
    with torch.no_grad():
        y_ref2, _, st2 = ref2(x, count=True)
    nat2 = NativeDeltaGRU(I, H, theta_x=1e6, theta_h=1e6, mode=MODE_SPARSE)
    nat2.weight_ih.data.copy_(ref.cell.weight_ih)
    nat2.weight_hh.data.copy_(ref.cell.weight_hh)
    nat2.bias_ih.data.copy_(ref.cell.bias_ih)
    nat2.bias_hh.data.copy_(ref.cell.bias_hh)
    with torch.no_grad():
        y_n2, _, stn = nat2(x, count=True)
    assert _max_abs(y_n2.numpy(), y_ref2.numpy()) < 3e-5
    assert stn.macs == st2.macs


def test_modes_agree():
    torch.manual_seed(5)
    I, H, T = 6, 64, 64
    x = torch.randn(1, T, I)
    ref = DeltaGRU(I, H, theta_x=0.2, theta_h=0.05)
    outs = []
    for mode in (MODE_DENSE, MODE_SPARSE, MODE_AUTO):
        nat = NativeDeltaGRU(I, H, theta_x=0.2, theta_h=0.05, mode=mode)
        nat.weight_ih.data.copy_(ref.cell.weight_ih)
        nat.weight_hh.data.copy_(ref.cell.weight_hh)
        nat.bias_ih.data.copy_(ref.cell.bias_ih)
        nat.bias_hh.data.copy_(ref.cell.bias_hh)
        with torch.no_grad():
            y, _ = nat(x)
        outs.append(y.numpy())
    assert _max_abs(outs[0], outs[1]) < 1e-6
    assert _max_abs(outs[0], outs[2]) < 1e-6


def test_imu_audio_shapes():
    """Smoke: IMU I=6 and audio I=40 at research θ."""
    torch.manual_seed(6)
    for I, H, T, tx, th in [
        (6, 64, 128, 0.31622776601683794, 0.03162277660168379),
        (40, 64, 97, 1.0, 0.1),
        (6, 128, 128, 0.31622776601683794, 0.03162277660168379),
    ]:
        x = torch.randn(1, T, I)
        ref = DeltaGRU(I, H, theta_x=tx, theta_h=th)
        with torch.no_grad():
            y_ref, _, _ = ref(x)
        nat = NativeDeltaGRU(I, H, theta_x=tx, theta_h=th, mode=MODE_AUTO)
        nat.weight_ih.data.copy_(ref.cell.weight_ih)
        nat.weight_hh.data.copy_(ref.cell.weight_hh)
        nat.bias_ih.data.copy_(ref.cell.bias_ih)
        nat.bias_hh.data.copy_(ref.cell.bias_hh)
        with torch.no_grad():
            y_n, _ = nat(x)
        err = _max_abs(y_n.numpy(), y_ref.numpy())
        assert err < 5e-5, (I, H, err)


def test_session_matches_oneshot():
    torch.manual_seed(7)
    I, H, T = 6, 32, 40
    x = torch.randn(1, T, I).numpy()
    ref = DeltaGRU(I, H, theta_x=0.2, theta_h=0.05)
    W_ih = ref.cell.weight_ih.detach().numpy()
    W_hh = ref.cell.weight_hh.detach().numpy()
    b_ih = ref.cell.bias_ih.detach().numpy()
    b_hh = ref.cell.bias_hh.detach().numpy()
    out1, h1, _ = native_delta_forward(x, W_ih, W_hh, b_ih, b_hh, 0.2, 0.05, mode=MODE_SPARSE)
    with DeltaGRUNativeSession(W_ih, W_hh, b_ih, b_hh, 0.2, 0.05, MODE_SPARSE) as sess:
        out2, h2, _ = sess.run(x, reset=True)
    assert _max_abs(out1, out2) < 1e-6
    assert _max_abs(h1, h2) < 1e-6


def test_approx_differs_and_exact_stable():
    """APPROX is labeled different math; EXACT must still match Python ref."""
    torch.manual_seed(8)
    I, H, T = 6, 32, 48
    x = torch.randn(1, T, I)
    ref = DeltaGRU(I, H, theta_x=0.1, theta_h=0.05)
    with torch.no_grad():
        y_ref, _, _ = ref(x)
    W_ih = ref.cell.weight_ih.detach().numpy()
    W_hh = ref.cell.weight_hh.detach().numpy()
    b_ih = ref.cell.bias_ih.detach().numpy()
    b_hh = ref.cell.bias_hh.detach().numpy()
    out_e, _, _ = native_delta_forward(
        x.numpy(), W_ih, W_hh, b_ih, b_hh, 0.1, 0.05, mode=MODE_SPARSE, gate=GATE_EXACT
    )
    out_a, _, _ = native_delta_forward(
        x.numpy(), W_ih, W_hh, b_ih, b_hh, 0.1, 0.05, mode=MODE_SPARSE, gate=GATE_APPROX
    )
    assert _max_abs(out_e, y_ref.numpy()) < 3e-5
    assert _max_abs(out_e, out_a) > 1e-3  # approx must actually differ


def main():
    tests = [
        test_build,
        test_theta0_matches_nn_gru,
        test_theta0_matches_python_delta,
        test_thresholds_match_python,
        test_edge_constant_input,
        test_edge_all_active_and_none,
        test_modes_agree,
        test_imu_audio_shapes,
        test_session_matches_oneshot,
        test_approx_differs_and_exact_stable,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    if failed:
        raise SystemExit(1)
    print(f"ALL {len(tests)} PASSED")


if __name__ == "__main__":
    main()
