# Profiling report — deltaGRU v0.3 vs v0.2.0

Machine: Apple Silicon (arm64). Method: section microbenches + end-to-end `scripts/bench_v03.py` (warmup 40, repeats 200, `torch` threads=1).

## Where v0.2.0 time went

At research best≤1% θ (IMU H=64, Γ≈0.85), a fused step is **not** matvec-bound.

| Section (synthetic e2e, T=128, H=64, Γ high) | Share |
|-----------------------------------------------|-------|
| Gate nonlinearities (`sigmoid`×2 + `tanh`) | **~70–75%** |
| Sparse column updates | ~5–10% |
| Threshold + index build | ~10% |
| Hat / state copies | ~5–10% |
| Weight pack + malloc (per one-shot call) | ~1–7% of wall clock |

Implication: at the operating points that matter for the research claim, speeding sparse matvec alone cannot deliver large end-to-end wins. Gate eval dominates.

At low sparsity (θ→0, Γ→0), Accelerate `sgemv` / dense delta path dominates; sparse can lose — `MODE_AUTO` still applies.

## What we measured and kept

### 1. Accelerate vForce gates (exact math)

Replace per-element `expf`/`tanhf` with `vvexpf` / `vvtanhf` over the H-vector.

- Gate microbench: ~403 ns → ~102 ns / step (H=64)
- Kernel e2e (no Python): ~0.039 ms → ~0.015 ms / seq (**~2.7×**), max abs err **0** vs scalar on test vectors
- Preserves logistic + tanh definition (clamp to ±80 only for overflow safety before `exp`)

### 2. Persistent `DeltaGRUHandle` / `DeltaGRUNativeSession`

Pack column-major weights **once**; reuse aligned workspace. Inference and fair benches use session `run`, not one-shot `delta_gru_forward`.

### 3. Compact `(idx, val)` sparse updates

Build index and nonzero values in the threshold pass; sparse axpy reads `vals[k]` instead of gathering `delta[idx[k]]`. Small but clean.

### 4. Hat pointer swap

Double-buffer `x_hat` / `h_hat`; swap pointers instead of `memcpy` each step.

### 5. Compiler flags

`clang -O3 -mcpu=native -ffp-contract=fast` + existing Accelerate link.

### 6. NEON sparse axpy

Explicit NEON in sparse column kernel (helps more at high nnz / large H; neutral-to-small at very high Γ).

## What we tried and rejected

| Idea | Result |
|------|--------|
| Fused 3-gate sparse axpy / interleaved `W` packs | **Slower** at Γ≳0.5 (write thrash across 3 accumulators) |
| Soft-sigmoid + Padé tanh (`GATE_APPROX`) | Faster (~20–30%), but **task accuracy collapse** (IMU ~−6 pp, audio ~−61 pp at best≤1% θ). Opt-in only; not default; not the DeltaGRU definition |
| Bitset change tracking | No win vs compact `(idx,val)` at H≤128 |
| Block-sparse columns | No measured win on IMU/audio change patterns |
| Quantization / reduced recurrent state | Not shipped — would change the math; left for future explicit study |

## End-to-end (session exact, best≤1% θ)

Typical on this Mac (see `results/latency_v03.csv` after `scripts/bench_v03.py`):

| Config | v0.2.0 sparse | v0.3 session sparse | vs nn.GRU |
|--------|---------------|---------------------|-----------|
| IMU H=64 | ~0.069 ms | ~0.039 ms | ~16× |
| Audio H=64 | ~0.057 ms | ~0.033 ms | ~15× |
| IMU H=128 | ~0.172 ms | ~0.101 ms | ~7× |
| Audio H=128 | ~0.121 ms | ~0.068 ms | ~8× |

Speedup vs v0.2.0 sparse ≈ **1.7–1.8×** at these points, almost entirely from gates + session reuse — not from “more sparsity.”

## Correctness

- `tests/test_native_delta.py`: native EXACT ≡ Python `DeltaGRU` reference (tight abs tol)
- `GATE_APPROX` deliberately differs; tested to diverge numerically
- v0.2.0 tag + `results/latency_v020_baseline.*` remain the reproducible prior baseline

## Bottlenecks that remain

1. **Gate nonlinearities** still largest exact-math cost; further wins need hardware transcendental units or accepted approximation + retuning
2. **Python / ctypes** overhead for tiny T; C handle API is the real inference path
3. At **low Γ**, dense Accelerate path wins — use `MODE_AUTO`
4. Batch>1, multi-layer, non-float32 not in scope
