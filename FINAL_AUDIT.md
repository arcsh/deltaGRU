# Final audit — Delta Networks for Streaming TinyML

Date: 2026-12-16. Platform: Apple Silicon Mac, CPU PyTorch, local only.

## What was audited

- Repository layout, git history (phases 0–4), checkpoints, `results/`, `figures/`, scripts, C bench.
- Phase 0 sanity gates vs `nn.GRU`.
- Phase 1 dense baselines (IMU/audio, H=64/128).
- Phase 2 post-hoc θ grids: **capped-batch (max_batches=30) vs full test**.
- Phase 3 delta-FT, static prune, signal-dependent Γ.
- ≤1% accuracy-drop claims vs correct baseline (θ=0 on same eval examples).
- IMU subject-level train/val/test separation.
- Preprocessing (causal z-score IMU; causal log-mel audio), class maps (HAPT 1–6; SC 12-way).
- Static prune vs delta MAC matching and FT fairness (same step budget).
- Headline numbers traced to JSON under `results/`.

## What was fixed

1. **Invalid ≤1% operating points from capped Phase 2.**  
   - Capped audio θ=0 accuracy ≈0.896 vs true dense/θ=0 **0.801** (lucky subset).  
   - Capped IMU best≤1% used \(\theta_x\approx0.032,\theta_h=0.1\) with Γ≈0.85, but full-test post-hoc accuracy **0.822** vs dense **0.837** = **1.5% drop** (fails the claim).  
   - **Fix:** `phase2_posthoc.py` defaults to `--max-batches 0` (full test), writes `phase3_operating_points.json` with drop vs θ=0. Re-ran sweep + Phase 3.

2. **New validated best≤1% points (full test):**  
   - IMU: \(\theta_x\approx0.316\), \(\theta_h\approx0.0316\), acc **0.828**, Γ **0.734**, drop **0.95%**, n=3885.  
   - Audio: \(\theta_x=1.0\), \(\theta_h=0.1\), acc **0.799**, Γ **0.876**, drop **0.23%**, n=4376.

3. **Documentation drift.** REPORT/BLOG/README still cited capped numbers and implied wall-clock savings from Γ. Rewritten to match full-test results and separate MAC / C / latency.

4. **Missing end-to-end latency measurement.** Added `scripts/bench_latency.py` → `results/latency_cpu.json` + `fig7a_latency_imu.png` / `fig7b_latency_audio.png`.

5. **Missing multi-seed variability.** Added `scripts/multiseed_validate.py` → `results/multiseed_h64.json` (seeds 42/43/44).

6. **Figures** regenerated from final JSONs with clearer axis semantics (higher/lower better), consistent colors, operating-point markers.

7. **Cleanup:** removed `requirements.txt.tmp`; README Phase 2 no longer recommends batch caps for claims.

## Experiments actually executed (this pass)

| Step | Command / artifact | Outcome |
|------|--------------------|---------|
| Phase 0 | `python scripts/phase0_sanity.py` | all_pass true |
| Phase 2 full | `phase2_posthoc.py --max-batches 0` | 128 configs; ops rewritten |
| Phase 3 | `phase3_delta_train.py --steps 300` | delta-FT, prune, signal Γ |
| C bench | `clang -O2 … && c_bench/delta_mv 64 64` | `results/c_bench.csv` |
| Latency | `bench_latency.py --threads 1` | 20 configs H=64/128 |
| Multiseed | `multiseed_validate.py --seeds 42 43 44` | dense/posthoc/FT stats |
| Figures | `phase4_figures.py` | fig1–fig7 |

Phase 1 dense checkpoints from prior seed-42 training were **reused** (still match `phase1_summary.json`); multiseed retrained H=64 densets under seed-tagged filenames without overwriting primary `*_dense_h64.pt`.

## Final validated results (trust these)

### Dense (seed 42)

| Model | Test acc |
|-------|----------|
| IMU H=64 | 0.837 |
| IMU H=128 | 0.860 |
| Audio H=64 | 0.801 |
| Audio H=128 | 0.877 |

### Best ≤1% post-hoc (full test, vs θ=0)

| Task | θ_x | θ_h | Acc | Γ | drop |
|------|-----|-----|-----|---|------|
| IMU | 0.316 | 0.0316 | 0.828 | 0.734 | 0.95% |
| Audio | 1.0 | 0.1 | 0.799 | 0.876 | 0.23% |

### Delta-FT vs prune @ matched average keep (seed 42)

| Task | Post-hoc | Delta-FT | Γ (FT) | Prune keep | Prune acc |
|------|----------|----------|--------|------------|-----------|
| IMU | 0.828 | **0.847** | 0.730 | 0.266 | 0.767 |
| Audio | 0.799 | **0.827** | 0.872 | 0.124 | 0.490 |

### Multiseed H=64 (mean±std, n=3)

| Metric | Value |
|--------|-------|
| IMU dense | 0.836±0.017 |
| Audio dense | 0.817±0.013 |
| IMU post-hoc @ best θ | 0.826±0.007 (Γ 0.719±0.013) |
| Audio post-hoc | 0.812±0.014 (Γ 0.870±0.009) |
| IMU delta-FT | 0.837±0.011 (Γ 0.715±0.013) |
| Audio delta-FT | 0.830±0.002 (Γ 0.868±0.008) |

### Subject split

Train users ∩ test users = ∅; val `{1,3,5}` ∩ test = ∅ (checked on `cache/imu_streams.pt`).

### Latency methodology (CPU, batch=1)

- Warmup 25, repeats 120, `torch.set_num_threads(1)`.
- Median and p95 of per-sequence `time.perf_counter` around forward.
- Dense = fused `nn.GRU`; Delta = reference DeltaGRU (Python step loop + dense matmul on thresholded Δ).
- **Result:** DeltaGRU slower (~5 ms IMU / ~3.9 ms audio @ best θ) than dense (~0.64 / ~0.49 ms). Analytic Γ ≠ wall-clock. Bookkeeping overhead vs dense at θ=0 ≈4.6×.
- **No energy claims.**

### C microbench methodology

- `delta_mv.c`: dense row-major matvec vs indexed column updates; H=N=64; 20k trials.
- Separate from full GRU and from PyTorch latency. Fig6 truncates sparsity>0.95 (sub-ns noise).

## Remaining limitations

- Analytic MACs only; no joules / MCU / Arduino.
- PyTorch path does not skip columns in BLAS — latency is reference cost.
- Synthetic audio streams for Γ-by-frame-type.
- HAPT instead of UCI HAR v1 RawData.
- Single-layer float GRU; no quantization.
- Prune match is average ops only.
- n=3 seeds → wide CI; headline tables use seed 42.

## Exact reproduction commands

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/phase0_sanity.py
python scripts/download_data.py          # if data missing
python scripts/cache_audio_feats.py      # if mel cache missing
python scripts/phase1_train.py --task both --epochs-imu 6 --epochs-audio 5
python scripts/phase2_posthoc.py --grid 8 --hidden 64 --max-batches 0
python scripts/phase3_delta_train.py --hidden 64 --steps 300
python scripts/multiseed_validate.py --seeds 42 43 44
python scripts/bench_latency.py --threads 1
clang -O2 -o c_bench/delta_mv c_bench/delta_mv.c && c_bench/delta_mv 64 64 | tee results/c_bench.csv
python scripts/phase4_figures.py
```

Verify numbers: compare REPORT tables to `results/phase1_summary.json`, `phase3_operating_points.json`, `phase3_summary.json`, `multiseed_h64.json`, `latency_cpu.json`.

## v0.2 native optimization (follow-on)

- `native/libdeltagru.dylib`: fused DeltaGRU, sparse column updates, adaptive dense/sparse.
- Correctness: `python tests/test_native_delta.py` — all pass (θ=0 vs `nn.GRU`; multi-θ vs Python).
- Benchmarks: `scripts/bench_native.py` → `results/latency_native.json`; figures `fig8a`–`fig10` (`phase5_native_figures.py`, same style as fig1–7).
- Headline wall-clock @ best≤1%: IMU H=64 sparse **~9.1×** vs `nn.GRU`; audio H=64 **~8.6×**. H=128 sparse beats native dense for Γ ≳ ~0.4–0.55; loses near θ=0.
- Python reference and `v0.1.0-research` tag preserved.

## Intentionally unfinished / out of scope

- MCU / int8 / EdgeDRNN hardware mapping / joules.
- Continuous far-field audio corpus.
- Multi-batch / multi-layer / GPU sparse kernels.
- Expanding architectures or datasets beyond this study.
