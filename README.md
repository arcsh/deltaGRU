# deltaGRU

**Compute only when something changes** — delta networks for streaming TinyML, with a **native sparse runtime** that actually runs faster on Apple Silicon.

Reproducible study of **DeltaGRU**: a GRU that propagates only activation changes above thresholds \(\theta_x,\theta_h\), measured on streaming **IMU** (HAPT RawData) and **Speech Commands** audio.

| Document | Role |
|----------|------|
| [`REPORT.md`](REPORT.md) | Technical write-up + results |
| [`BLOG_DRAFT.md`](BLOG_DRAFT.md) | Narrative |
| [`DECISIONS.md`](DECISIONS.md) | Design choices |
| [`FINAL_AUDIT.md`](FINAL_AUDIT.md) | Validation audit trail |

**Tags:** `v0.1.0-research` = audited Python baseline (slow). `v0.2.0` = native optimized runtime.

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
| Native dense DeltaGRU | ~0.21 ms | ~3× |
| **Native sparse DeltaGRU** | **~0.069 ms** | **~9×** |

Same story on audio H=64 best≤1% (Γ≈0.89): native sparse **~8.6×** vs `nn.GRU`.

**Central answer:** On this Mac, native sparse DeltaGRU outperforms fused `nn.GRU` across the tested H=64 operating points, and beats a native dense Delta baseline whenever sparsity is nontrivial. At **H=128**, sparse loses to native dense near θ=0 (Γ≈0) and wins once Γ ≳ **~0.42–0.55** (synthetic / real mid points). Research best≤1% θ is well above that crossover. See `results/latency_native.json`, `fig8`–`fig10`.

No energy (joules) claims.

## Trust boundaries

1. Analytic MAC / Γ from `DeltaStats`
2. C matvec microbench (`c_bench/`, `native` matvec crossover)
3. PyTorch Python DeltaGRU latency (`scripts/bench_latency.py`)
4. **Native** end-to-end latency (`scripts/bench_native.py`) — the runtime that can realize sparsity

## Setup (Apple Silicon)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make -C native          # builds native/libdeltagru.dylib (clang -O3 + Accelerate)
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
python scripts/bench_native.py --threads 1           # native dense/sparse/auto
python scripts/phase4_figures.py
python scripts/phase5_native_figures.py
```

## Layout

| Path | Role |
|------|------|
| `src/delta_gru.py` | Reference DeltaGRU + analytic counters |
| `src/native_delta.py` | ctypes wrapper → `libdeltagru.dylib` |
| `native/` | Fused C DeltaGRU (sparse columns + adaptive) |
| `tests/test_native_delta.py` | Numerical agreement tests |
| `scripts/bench_native.py` | End-to-end native benchmarks + crossover |
| `figures/fig8–fig10` | Native latency / crossover / speedup |

## Limitations

- Analytic MACs ≠ joules; no MCU deploy in this repo.
- Python reference DeltaGRU remains slow (preserved for research reproducibility).
- Native path is **inference, batch=1, float32, single layer**.
- At large H and low sparsity, dense (Accelerate) can beat sparse — use `MODE_AUTO`.
- Synthetic audio streams for Γ-by-frame-type; HAPT instead of UCI HAR v1 RawData.

## License

Research code. Datasets retain original licenses (UCI HAPT, Speech Commands).
