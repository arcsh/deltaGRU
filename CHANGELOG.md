# Changelog

## v0.3.0 — profile-driven native speedups (2026-12-16)

- Profile: at research Γ, **gate nonlinearities dominate** (~70%+); matvec secondary.
- Exact-math wins: Accelerate `vvexpf`/`vvtanhf`, persistent `DeltaGRUHandle` / `DeltaGRUNativeSession`, compact `(idx,val)` sparse axpy, hat pointer-swap, `-mcpu=native`.
- Bench: `scripts/bench_v03.py`; baseline freeze `results/latency_v020_baseline.*`; report `PROFILE.md`.
- **Measured (Apple Silicon, batch=1, session EXACT, best≤1% θ):** IMU H=64 **~16.5×** vs `nn.GRU`, **~1.80×** vs v0.2.0 sparse; audio H=64 **~14.8×** / **~1.71×**.
- Rejected: fused 3-gate sparse (slower), bitset (no win), soft-sigmoid+Padé approx (task accuracy collapse; kept as opt-in `GATE_APPROX` only).
- Correctness tests expanded (session ≡ one-shot; EXACT ≡ Python; APPROX diverges).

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
