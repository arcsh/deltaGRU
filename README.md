# deltaGRU

**Compute only when something changes** — delta networks for streaming TinyML, with a **native sparse runtime** that actually runs faster on Apple Silicon.

Reproducible study of **DeltaGRU**: a GRU that propagates only activation changes above thresholds \(\theta_x,\theta_h\), measured on streaming **IMU** (HAPT RawData) and **Speech Commands** audio.

| Document | Role |
|----------|------|
| [`REPORT.md`](REPORT.md) | Technical write-up + results |
| [`PROFILE.md`](PROFILE.md) | v0.3 profiling: bottlenecks + what sped up |
| [`BLOG_DRAFT.md`](BLOG_DRAFT.md) | Narrative |
| [`DECISIONS.md`](DECISIONS.md) | Design choices |
| [`FINAL_AUDIT.md`](FINAL_AUDIT.md) | Validation audit trail |

**Tags:** `v0.1.0-research` = audited Python baseline (slow). `v0.2.0` = first native sparse runtime. **`v0.3.0`** = profile-driven kernel (vForce gates + persistent handle).

## Research question

Natural IMU and speech streams are temporally redundant. Can a DeltaGRU skip a large fraction of column updates on quiet frames while staying within **~1%** of dense accuracy — and **at what sparsity, if any, does that translate to wall-clock speedup** on a Mac?

## Principal results (Apple Silicon Mac, CPU)

### Accuracy / analytic sparsity (full test, H=64, seed 42)

| Stream | Best ≤1% θ | Acc | Γ (skipped ops) | vs dense |
|--------|------------|-----|-----------------|----------|
| IMU | θₓ≈0.316, θₕ≈0.032 | 0.828 | **0.734** | −0.95% |
| Audio | θₓ=1.0, θₕ=0.1 | 0.799 | **0.876** | −0.23% |

Delta fine-tune beats static prune at matched average keep-fraction.

### Measured end-to-end latency (batch=1) — not the same as MAC estimates

| Impl @ IMU H=64 best≤1% (Γ≈0.85) | Median latency | vs `nn.GRU` |
|----------------------------------|----------------|-------------|
| Fused PyTorch `nn.GRU` | ~0.63 ms | 1× |
| Python DeltaGRU (reference) | ~5.1 ms | **0.12×** (slower) |
| Native sparse v0.2.0 | ~0.069 ms | ~9× |
| **Native sparse v0.3.0 (session)** | **~0.038 ms** | **~16.5×** |

Audio H=64 best≤1%: v0.3 sparse **~14.8×** vs `nn.GRU`, **~1.7×** vs v0.2. Same math; speedup from vForce gates + packed-once handle (see `PROFILE.md`). At H=128 low Γ, dense/`MODE_AUTO` can still beat forced sparse.

No energy (joules) claims.

## Trust boundaries

1. Analytic MAC / Γ from `DeltaStats`
2. C matvec microbench (`c_bench/`, `native` matvec crossover)
3. PyTorch Python DeltaGRU latency (`scripts/bench_latency.py`)
4. **Native** end-to-end latency (`scripts/bench_v03.py`) — session API realizes sparsity + gate wins
5. Frozen v0.2.0 numbers: `results/latency_v020_baseline.*`

## Setup (Apple Silicon)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make -C native          # clang -O3 -mcpu=native + Accelerate
```

## Reproduce

```bash
# Research pipeline (accuracy / Γ)
python scripts/phase0_sanity.py
python scripts/download_data.py && python scripts/cache_audio_feats.py
python scripts/phase1_train.py --task both --epochs-imu 6 --epochs-audio 5
python scripts/phase2_posthoc.py --grid 8 --hidden 64 --max-batches 0
python scripts/phase3_delta_train.py --hidden 64 --steps 300

# Correctness (native ≡ Python reference)
python tests/test_native_delta.py

# Latency
python scripts/bench_latency.py --threads 1          # Python reference (slow)
python scripts/bench_v03.py --threads 1              # v0.3 native + vs v0.2 baseline
python scripts/phase4_figures.py
python scripts/phase5_native_figures.py
```

## Layout

| Path | Role |
|------|------|
| `src/delta_gru.py` | Reference DeltaGRU + analytic counters |
| `src/native_delta.py` | ctypes wrapper + `DeltaGRUNativeSession` |
| `native/` | Fused C DeltaGRU (sparse columns + vForce gates + handle) |
| `tests/test_native_delta.py` | Numerical agreement tests |
| `scripts/bench_v03.py` | End-to-end native benchmarks + crossover + vs v0.2 |
| `PROFILE.md` | Bottleneck analysis and rejected opts |
| `figures/fig8a–fig10` | Native latency / crossover / speedup |

## Limitations

- Analytic MACs ≠ joules; no MCU deploy in this repo.
- Python reference DeltaGRU remains slow (preserved for research reproducibility).
- Native path is **inference, batch=1, float32, single layer**.
- At large H and low sparsity, dense (Accelerate) can beat sparse — use `MODE_AUTO`.
- `GATE_APPROX` is experimental and accuracy-breaking; default is EXACT.
- Synthetic audio streams for Γ-by-frame-type; HAPT instead of UCI HAR v1 RawData.

## License

Research code. Datasets retain original licenses (UCI HAPT, Speech Commands).
