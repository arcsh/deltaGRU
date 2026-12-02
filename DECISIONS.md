torch==2.15.0 (Py3.14 only ships ≥2.9): pin available wheel.
Follow EdgeDRNN DeltaGRU eqs (separate M_hc for candidate): Neil 2017 uses same delta idea on GRU; EdgeDRNN gives explicit M_xc/M_hc split.
θ=0 ops gate: allow <2% miss from exact-zero Δh; dense_macs must match analytic.
