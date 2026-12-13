# Changelog

## v0.2.0 — native sparse runtime (2026-12-16)

- Add `native/delta_gru.c`: fused DeltaGRU with real column-sparse matvec + adaptive dense/sparse.
- Add `src/native_delta.py` ctypes bindings and `tests/test_native_delta.py`.
- Add `scripts/bench_native.py` end-to-end latency + sparsity crossover sweeps.
- Add figures `fig8`–`fig10`; update REPORT / README / blog with measured speedups.
- **Measured (Apple Silicon, batch=1):** at research best≤1% θ, native sparse ≈ **9.1×** (IMU H=64) and **8.6×** (audio H=64) vs fused `nn.GRU`; H=128 sparse beats native dense for Γ ≳ ~0.4–0.55.
- Python DeltaGRU reference preserved (still ~8× slower than `nn.GRU`).

## v0.1.0-research — audited baseline

- Full-test ≤1% operating points, multiseed, Python CPU latency, figures fig1–fig7.
- Analytic Γ 0.73 (IMU) / 0.88 (audio); Python path does **not** realize wall-clock speedup.
