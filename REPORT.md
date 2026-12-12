# Compute Only When Something Changes: Delta Networks for Streaming TinyML

## Hypothesis

Natural IMU and speech streams are temporally redundant. A GRU that propagates only activation changes above thresholds \(\theta_x,\theta_h\) (a **DeltaGRU**) should skip a large fraction of column updates on quiet frames while staying within about **1%** of the dense accuracy on the same evaluation examples. At matched average operation count, that **signal-dependent** temporal sparsity should beat **static** magnitude pruning, which pays the sparsity tax on every frame.

## Setup

- **Hardware:** Apple Silicon Mac, CPU PyTorch (`torch.set_num_threads(1)` for latency). Optional C microbench: `clang -O2`.
- **Code:** `src/delta_gru.py` — EdgeDRNN-style accumulation with separate \(M_{xc},M_{hc}\) for the candidate gate. At \(\theta=0\), DeltaGRU matches `nn.GRU` (Phase 0).
- **Data:**
  - **IMU:** HAPT RawData (UCI 341), 50 Hz acc+gyro, activities 1–6. Official subject split (train/test disjoint; val users `{1,3,5}` carved from train). Causal running z-score. Windows 128 @ hop 64.
  - **Audio:** Speech Commands v2, 12-way clip classification on causal log-mel (40 bands, 25 ms / 10 ms, `center=False`). Synthetic 30–60 s concatenations for stream Γ only.
- **Models:** single-layer float GRU classifiers, hidden 64 (primary) and 128.
- **Primary seed:** 42 (`src.utils.seed_all`). Variability: seeds `{42,43,44}` in `results/multiseed_h64.json`.

Decisions: `DECISIONS.md`. Audit trail: `FINAL_AUDIT.md`.

## DeltaGRU (math + implementation)

Keep last-propagated memories \(\hat{x},\hat{h}\). Thresholded deltas:

\[
\Delta x_t = (x_t-\hat{x})\odot\mathbf{1}_{|x_t-\hat{x}|\ge\theta_x}
\]

(and likewise for \(\Delta h\)). Accumulate \(M_t = M_{t-1} + W\Delta_t\). Reset/update gates share joint memories; the candidate uses **separate** \(M_{xc}\) and \(M_{hc}\) so \(n_t=\tanh(M_{xc}+r_t\odot M_{hc})\) matches PyTorch GRU. Op counters charge \(3H\) MACs per nonzero Δ column (analytic estimate — not wall-clock, not joules).

Straight-through estimator on the threshold mask enables delta-aware fine-tuning.

## Phase 0 — Sanity gates

Source: `results/phase0_sanity.json` — **all_pass: true**

| Gate | Result |
|------|--------|
| θ=0 vs `nn.GRU` (1000 steps) | max abs err ≈ 2.2e-6 |
| θ=0 counted ops ≈ dense analytic | ratio ≈ 0.987 (exact-zero Δh) |
| Constant input → Δx ops ≈ 0 after t=0 | PASS |
| Large θ → ops ≈ 0, finite outputs | PASS |

## Phase 1 — Dense baselines

Source: `results/phase1_summary.json` (seed 42)

| Model | Test accuracy |
|-------|---------------|
| IMU H=64 | 0.837 |
| IMU H=128 | 0.860 |
| Audio clip H=64 | 0.801 |
| Audio clip H=128 | 0.877 |

3-seed H=64 dense: IMU **0.836±0.017**, audio **0.817±0.013** (`results/multiseed_h64.json`).

## Phase 2 — Post-hoc thresholds (full test set)

8×8 log-spaced \((\theta_x,\theta_h)\) including 0, evaluated on the **entire** test set (IMU n=3885, audio n=4376). Earlier capped-batch sweeps are obsolete: they inflated audio accuracy and selected an IMU θ that failed the ≤1% rule on full data.

Baseline for the ≤1% rule: **θ=0 DeltaGRU on the same examples** (matches dense checkpoint accuracy).

**Best temporal sparsity with ≤1% drop:**

| Stream | θ_x | θ_h | Acc | Γ (skipped ops) | ops/dense | drop vs θ=0 |
|--------|-----|-----|-----|-----------------|-----------|-------------|
| IMU | 0.316 | 0.0316 | 0.828 | **0.734** | 0.266 | 0.95% |
| Audio | 1.0 | 0.1 | 0.799 | **0.876** | 0.124 | 0.23% |

Sources: `results/phase2_posthoc.json`, `results/phase3_operating_points.json`. Figures: `fig2a_pareto_imu.png`, `fig2b_pareto_audio.png`, `fig3a_theta_accuracy.png`, `fig3b_theta_sparsity.png`.

## Phase 3 — Delta fine-tune, prune control, signal Γ

Source: `results/phase3_summary.json`

### Delta fine-tune vs post-hoc (same θ)

STE + light activation L1; 300 Adam steps.

| Config | Post-hoc acc | Delta-FT acc | Γ |
|--------|--------------|--------------|---|
| IMU best≤1% | 0.828 | **0.847** | 0.730 |
| Audio best≤1% | 0.799 | **0.827** | 0.872 |

3-seed delta-FT at those θ: IMU **0.837±0.011** (Γ 0.715±0.013); audio **0.830±0.002** (Γ 0.868±0.008).

### Static magnitude pruning at matched average keep-fraction

Same step budget; keep fraction ≈ post-hoc `mac_ratio`.

| Config | Keep | Acc | Delta-FT @ same ops regime |
|--------|------|-----|----------------------------|
| IMU prune @ best≤1% | 0.266 | **0.767** | **0.847** |
| Audio prune @ best≤1% | 0.124 | **0.490** | **0.827** |
| IMU prune @ ~50% keep | 0.492 | 0.850 | 0.850 (mid δ-FT) |

At aggressive sparsity, temporal deltas win. Near 50% keep, methods are close on IMU.

### Signal dependence (best≤1% θ)

| Activity | Γ |
|----------|---|
| WALKING | 0.623 |
| WALKING_UPSTAIRS | 0.694 |
| WALKING_DOWNSTAIRS | 0.590 |
| SITTING | **0.977** |
| STANDING | **0.962** |
| LAYING | **0.980** |

Audio synthetic stream: silence **0.996**; noise 0.893; speech 0.892.

## Actual CPU latency (separate from MAC estimates)

Source: `results/latency_cpu.json`. Batch-size-1 streaming sequences, warmup 25, 120 repeats, 1 thread.

| Task H=64 | Dense median | DeltaGRU @ best≤1% median (p95) | Analytic Γ |
|-----------|--------------|----------------------------------|------------|
| IMU | 0.64 ms | 5.02 ms (5.15) | ~0.85 on that window |
| Audio | 0.49 ms | 3.89 ms (3.98) | ~0.89 on that clip |

**Interpretation:** this PyTorch DeltaGRU still runs dense `Δ @ W.T` matmuls inside a Python timestep loop. Analytic MAC savings do **not** translate to wall-clock speedups here. θ=0 DeltaGRU is already ~4–5× slower than fused `nn.GRU` (bookkeeping / loop overhead).

### C microbenchmark (also separate)

`c_bench/delta_mv.c` — one gate’s dense vs column-indexed matvec, H=N=64. Speedup crosses ~1× near **50%** sparsity; at 90% ≈6× on this CPU. Bookkeeping can lose at low sparsity (25% → 0.87×). Not a full GRU; not energy.

## Figures

| File | Content |
|------|---------|
| `fig1a_headline_imu.png` | ~60 s IMU: signal / activity / % ops |
| `fig1b_headline_audio.png` | Audio stream: log-mel / tag / % ops |
| `fig2a_pareto_imu.png` | IMU accuracy vs ops: dense, post-hoc, delta-FT, prune |
| `fig2b_pareto_audio.png` | Audio accuracy vs ops (same series) |
| `fig3a_theta_accuracy.png` | θ grid — test accuracy (IMU + audio) |
| `fig3b_theta_sparsity.png` | θ grid — temporal sparsity Γ |
| `fig4a_sparsity_imu.png` | Γ by activity |
| `fig4b_sparsity_audio.png` | Γ by silence / noise / speech |
| `fig5_neuron_raster_*.png` | Hidden-unit update rasters |
| `fig6_c_speedup.png` | C speedup vs sparsity |
| `fig7a_latency_imu.png` | IMU end-to-end CPU latency by operating point |
| `fig7b_latency_audio.png` | Audio end-to-end CPU latency by operating point |

## Limitations

1. Op/byte counts are **analytic column-skip estimates**, not SoC energy. No joules claimed.
2. PyTorch DeltaGRU does **not** implement sparse column kernels; CPU latency is a reference-cost measurement, not a hardware upper bound.
3. C bench is a single matvec kernel, not a full GRU or MCU deploy.
4. Audio “streams” are synthetic concatenations, not always-on far-field audio.
5. HAPT substituted for UCI HAR v1 (no RawData in that zip).
6. Single-layer float GRU only; no int8 / multi-layer path.
7. Static prune matches **average** ops, not the same dynamic schedule.
8. Headline tables use seed 42; multiseed CI are wide for n=3.

## Repro

See `README.md` and `FINAL_AUDIT.md`.
