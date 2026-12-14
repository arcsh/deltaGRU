# Native DeltaGRU (`libdeltagru.dylib`)

Fused float32 DeltaGRU for macOS Apple Silicon (batch=1).

```bash
make            # clang -O3 -mcpu=native -framework Accelerate
```

Python: `src/native_delta.py`

| API | Use |
|-----|-----|
| `DeltaGRUNativeSession` / `delta_gru_create`+`run` | **Preferred** — pack once, reuse workspace |
| `native_delta_forward` / `delta_gru_forward` | One-shot (repacks); fine for tests |
| `GATE_EXACT` (default) | Logistic + tanh (vForce); matches research math |
| `GATE_APPROX` | Soft-sigmoid + Padé tanh — **different math**, accuracy-breaking |

Modes: `DENSE`, `SPARSE`, `AUTO` (per-step keep-fraction threshold).

Correctness: `python tests/test_native_delta.py`.

Profiling notes: `../PROFILE.md`.
