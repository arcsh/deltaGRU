# Decisions

- **torch==2.15.0** (Py3.14 only ships ≥2.9): pin available wheel.
- Follow EdgeDRNN DeltaGRU eqs (separate `M_hc` for candidate). Neil 2017 uses same delta idea on GRU; EdgeDRNN gives explicit `M_xc`/`M_hc` split.
- θ=0 ops gate: allow <2% miss from exact-zero Δh; `dense_macs` must match analytic.
- UCI HAR v1 zip has no RawData; use **HAPT (UCI 341)** RawData — same 6 activities; transitions (act>6) ignored.
- `M_hc` init keeps `b_hn` (PyTorch GRU layout); EdgeDRNN sets `M_hc,0=0` — kept for θ=0 ≡ `nn.GRU`.
- **≤1% operating points** selected on **full test set** vs θ=0 on identical examples (`phase2_posthoc.py --max-batches 0`). Capped-batch Phase 2 discarded for claims.
- IMU val subjects `{1,3,5}` carved from official train; test subjects disjoint (verified empty intersection).
- Static prune control matches **average** `mac_ratio`, same FT step budget — not identical dynamic schedule.
- Latency script measures reference PyTorch DeltaGRU (dense BLAS on thresholded Δ, Python step loop). Not energy; not sparse-kernel speedup.
- Primary tables: seed 42. Variability: seeds 42/43/44 in `multiseed_h64.json` only at best≤1% θ, H=64.
- No Arduino / MCU / cloud / purchased hardware in this pass.
