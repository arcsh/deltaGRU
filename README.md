# Delta Networks for Streaming TinyML

Reproducible study: **delta GRUs** that propagate only activation changes above a threshold, measured on streaming **IMU** (HAPT RawData) and **Speech Commands** audio.

Full write-up: [`REPORT.md`](REPORT.md) · Narrative: [`BLOG_DRAFT.md`](BLOG_DRAFT.md) · Choices: [`DECISIONS.md`](DECISIONS.md)

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## One command per phase

```bash
# Phase 0 — DeltaGRU ≡ nn.GRU at θ=0; op counters; sanity gates
python scripts/phase0_sanity.py

# Data (once)
python scripts/download_data.py
# HAPT RawData (if UCI HAR zip has no RawData — already scripted in download notes)
# Speech mel cache
python scripts/cache_audio_feats.py

# Phase 1 — dense GRU baselines (IMU + audio, H=64/128)
python scripts/phase1_train.py --task both --epochs-imu 6 --epochs-audio 5

# Phase 2 — post-hoc θ_x × θ_h sweep + Pareto data
python scripts/phase2_posthoc.py --grid 8 --hidden 64 --max-batches 30

# Phase 3 — delta-aware fine-tune, static prune control, signal Γ
python scripts/phase3_delta_train.py --hidden 64 --steps 300

# Optional C microbench
clang -O2 -o c_bench/delta_mv c_bench/delta_mv.c && c_bench/delta_mv 64 64 | tee results/c_bench.csv

# Phase 4 — figures
python scripts/phase4_figures.py
```

Results land in `results/`; figures in `figures/`; checkpoints in `checkpoints/`.

## Layout

| Path | Role |
|------|------|
| `src/delta_gru.py` | DeltaGRU + op counters |
| `src/models.py` | Dense / delta classifiers |
| `src/data_imu.py` / `data_audio*.py` | Streams & datasets |
| `scripts/phase*.py` | Pipeline |
| `c_bench/` | Column-skip matvec timing |
