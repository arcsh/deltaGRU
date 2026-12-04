torch==2.15.0 (Py3.14 only ships ≥2.9): pin available wheel.
Follow EdgeDRNN DeltaGRU eqs (separate M_hc for candidate): Neil 2017 uses same delta idea on GRU; EdgeDRNN gives explicit M_xc/M_hc split.
θ=0 ops gate: allow <2% miss from exact-zero Δh; dense_macs must match analytic.
UCI HAR v1 zip has no RawData; use HAPT (UCI 341) RawData — same 6 activities + transitions ignored (act>6).
M_hc init keeps b_hn (PyTorch GRU layout); EdgeDRNN sets M_hc,0=0 — logged for θ=0 nn.GRU match.
