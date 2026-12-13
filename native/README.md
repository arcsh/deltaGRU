# Native DeltaGRU (`libdeltagru.dylib`)

Fused float32 DeltaGRU for macOS Apple Silicon (batch=1).

```bash
make            # clang -O3 -framework Accelerate
```

Python entry: `src/native_delta.py` (`NativeDeltaGRU`, `native_delta_forward`).

Modes: `DENSE` (Accelerate gemv on Δ), `SPARSE` (indexed column updates on column-major packs), `AUTO` (per-step keep-fraction threshold).

Correctness: `python tests/test_native_delta.py`.
