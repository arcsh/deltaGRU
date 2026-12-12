# deltaGRU

**Compute only when something changes** — delta networks for streaming TinyML.

Reproducible study of **DeltaGRU**: a GRU that propagates only activation changes above thresholds \(\theta_x,\theta_h\), measured on streaming **IMU** (HAPT RawData) and **Speech Commands** audio.

| Document | Role |
|----------|------|
| [`REPORT.md`](REPORT.md) | Technical write-up + results |
| [`BLOG_DRAFT.md`](BLOG_DRAFT.md) | Narrative |
| [`DECISIONS.md`](DECISIONS.md) | Design choices |
| [`FINAL_AUDIT.md`](FINAL_AUDIT.md) | Validation audit trail |

## Research question

Natural IMU and speech streams are temporally redundant. Can a DeltaGRU skip a large fraction of column updates on quiet frames while staying within **~1%** of dense accuracy — and does that **signal-dependent** sparsity beat static magnitude pruning at matched average op count?

## Principal results (Apple Silicon Mac, CPU)

**Accuracy / analytic sparsity (full test set, H=64, seed 42):**

| Stream | Best ≤1% θ | Acc | Γ (skipped ops) | vs dense |
|--------|------------|-----|-----------------|----------|
| IMU | θₓ≈0.316, θₕ≈0.032 | 0.828 | **0.734** | −0.95% |
| Audio | θₓ=1.0, θₕ=0.1 | 0.799 | **0.876** | −0.23% |

At matched average keep-fraction, delta fine-tune beats static prune (IMU 0.847 vs 0.767; audio 0.827 vs 0.490).

**Measured PyTorch CPU latency (batch=1) is separate from MAC estimates.** The reference Python DeltaGRU is **slower** than fused `nn.GRU` (~5 ms vs ~0.64 ms IMU @ best θ) because it still runs dense matmuls inside a Python timestep loop. Analytic Γ ≠ wall-clock. See `results/latency_cpu.json`.

No energy (joules) claims.

## Trust boundaries

Keep these measurements **separate**:

1. Analytic MAC / Γ from `DeltaStats`
2. C microbenchmark wall time (`c_bench/` — single matvec)
3. PyTorch end-to-end CPU latency (`scripts/bench_latency.py`)
4. Native optimized kernel latency (when present — see tags after `v0.1.0-research`)

## Setup (Apple Silicon)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

```bash
python scripts/phase0_sanity.py
python scripts/download_data.py
python scripts/cache_audio_feats.py
python scripts/phase1_train.py --task both --epochs-imu 6 --epochs-audio 5
python scripts/phase2_posthoc.py --grid 8 --hidden 64 --max-batches 0
python scripts/phase3_delta_train.py --hidden 64 --steps 300
python scripts/multiseed_validate.py --seeds 42 43 44
python scripts/bench_latency.py --threads 1
clang -O2 -o c_bench/delta_mv c_bench/delta_mv.c && c_bench/delta_mv 64 64 | tee results/c_bench.csv
python scripts/phase4_figures.py
```

Outputs: `results/`, `figures/`. Checkpoints are local (`checkpoints/`, gitignored) and rebuilt by Phase 1 / 3.

## Layout

| Path | Role |
|------|------|
| `src/delta_gru.py` | Reference DeltaGRU + analytic op counters |
| `src/models.py` | Dense / delta classifiers |
| `src/data_*.py` | IMU / audio streams |
| `scripts/phase*.py` | Experiment pipeline |
| `scripts/bench_latency.py` | End-to-end CPU latency |
| `c_bench/` | Column-skip matvec microbench |
| `figures/` | Publication figures |

## Limitations

- Analytic MACs only for sparsity claims; no joules / MCU deploy.
- Reference PyTorch DeltaGRU does not skip columns in BLAS.
- Synthetic audio streams for Γ-by-frame-type.
- HAPT substituted for UCI HAR v1 (no RawData in that zip).
- Single-layer float GRU; no quantization.

## License

Research code; see repository for terms. Datasets retain their original licenses (UCI HAPT, Speech Commands).
