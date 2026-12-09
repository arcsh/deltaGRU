# Compute Only When Something Changes: Delta Networks for Streaming TinyML

## Setup

- **Hardware:** Apple Silicon (CPU PyTorch). Optional C microbench with `clang -O2`.
- **Code:** `src/delta_gru.py` — DeltaGRU matching EdgeDRNN accumulation (`M_r`, `M_u`, `M_xc`, `M_hc`), θ=0 ≡ `nn.GRU`.
- **Data:**
  - IMU: HAPT RawData (UCI 341) — continuous 50 Hz acc+gyro; activities 1–6; subject split as UCI HAR. Causal running z-score.
  - Audio: Speech Commands v2, 10 keywords + unknown + silence; log-mel 40 bands, 25 ms / 10 ms, `center=False`. Clip task for accuracy; synthetic 30–60 s streams for sparsity analysis.
- **Models:** single-layer GRU classifiers, hidden 64 and 128.
- **Seeds:** fixed via `src.utils.seed_all(42)`.

Decisions and compromises: see `DECISIONS.md`.

## Phase 0 — Sanity gates

Source: `results/phase0_sanity.json` — **all_pass: true**

| Gate | Result |
|------|--------|
| θ=0 vs `nn.GRU` over 1000 steps | max abs err ≈ 2.2e-6 (< 1e-5) |
| θ=0 counted ops ≈ dense analytic | ratio ≈ 0.987 (exact-zero Δh) |
| Constant input → input Δ ops ≈ 0 after t=0 | PASS |
| Large θ → ops ≈ 0, finite outputs | PASS |

## Phase 1 — Dense baselines

Source: `results/phase1_summary.json`

| Model | Test accuracy |
|-------|---------------|
| IMU H=64 | 0.837 |
| IMU H=128 | 0.860 |
| Audio clip H=64 | 0.801 |
| Audio clip H=128 | 0.877 |

Sweeps and Phase 3 use **H=64** as the primary TinyML size.

## Phase 2 — Post-hoc thresholds

8×8 log-spaced `(θ_x, θ_h)` grid including 0. Metrics on held-out windows/clips (`results/phase2_posthoc.json`).

**Best temporal sparsity with ≤1% accuracy drop vs θ=0 on the same eval set:**

| Stream | θ_x | θ_h | Acc | Γ (skipped ops) | ops / dense |
|--------|-----|-----|-----|-----------------|-------------|
| IMU | 0.032 | 0.1 | 0.800 | **0.853** | 0.147 |
| Audio | 1.0 | 0.1 | 0.888 | **0.877** | 0.123 |

Figures: `figures/fig2_pareto.png`, `figures/fig3_theta_heatmaps.png`.

## Phase 3 — Delta-aware training & controls

Source: `results/phase3_summary.json`

### Delta fine-tune vs post-hoc (same θ)

Straight-through estimator on the threshold mask; optional L1 on activations; 300 Adam steps.

| Config | Post-hoc acc | Delta-FT acc | Γ |
|--------|--------------|--------------|---|
| IMU best1pct | 0.822 | **0.846** | 0.843 |
| Audio best1pct | 0.799 | **0.827** | 0.872 |

Delta-aware fine-tune recovers accuracy at aggressive θ (often above the dense Phase-1 checkpoint on IMU).

### Static magnitude pruning at matched ops

Prune GRU weights to the same average keep-fraction as delta `mac_ratio`, fine-tune same step budget.

| Config | Keep fraction | Acc |
|--------|---------------|-----|
| IMU prune @ ~15.6% keep | 0.156 | **0.380** |
| Audio prune @ ~12.4% keep | 0.124 | **0.490** |
| IMU delta-FT @ same ops | — | **0.846** |
| Audio delta-FT @ same ops | — | **0.827** |

**Verdict:** at high sparsity (≈85% ops skipped), **temporal delta sparsity beats static weight pruning** by a wide margin. At moderate sparsity (~50% keep, mid operating point), prune and delta are closer (IMU prune mid acc 0.851 vs delta 0.850).

### Signal dependence

At IMU best1pct θ:

| Activity | Γ |
|----------|---|
| WALKING | 0.775 |
| WALKING_UPSTAIRS | 0.811 |
| WALKING_DOWNSTAIRS | 0.760 |
| SITTING | **0.971** |
| STANDING | **0.960** |
| LAYING | **0.969** |

Audio synthetic stream:

| Frame type | Γ |
|------------|---|
| silence | **0.996** |
| noise | 0.893 |
| speech | 0.892 |

Figure: `figures/fig4_sparsity_by_class.png`.

### Optional C microbench

`c_bench/delta_mv.c` — dense vs column-indexed matvec, H=N=64. Results: `results/c_bench.csv`, `figures/fig6_c_speedup.png`.

Speedup crosses 1× near **~50% sparsity**; at 90% sparsity ≈5.9× on this microbench. Bookkeeping overhead can lose at low sparsity (25% zeros → 0.87×).

## Figures

| File | Content |
|------|---------|
| `fig1a_headline_imu.png` | ~60 s IMU: signal / activity / % ops |
| `fig1b_headline_audio.png` | Audio stream: log-mel / tag / % ops |
| `fig2_pareto.png` | Acc vs ops: dense, post-hoc, delta-FT, prune |
| `fig3_theta_heatmaps.png` | θ grid: accuracy & Γ |
| `fig4_sparsity_by_class.png` | Γ by activity / speech-silence |
| `fig5_neuron_raster_*.png` | Hidden-unit update rasters |
| `fig6_c_speedup.png` | C speedup vs sparsity |

## Limitations

1. Op/byte counts are **analytic column-skip estimates**, not full SoC energy. C bench is a single matvec, not a full GRU.
2. Post-hoc Phase-2 eval uses a **batch cap** (30 batches) for grid speed; Phase-3 full test loaders for trained models.
3. Audio “stream” labels are synthetic concatenations, not continuous far-field recording.
4. HAPT used instead of UCI HAR v1 (no RawData in that zip).
5. Single-layer GRU only; no quantization / int8 path in this pass.
6. Static prune control matches **average** ops, not the same dynamic schedule.

## Repro

See `README.md` for one command per phase.
