/* Native DeltaGRU (batch=1) for Apple Silicon.
 * Matches src/delta_gru.py EdgeDRNN-style memories at float32.
 *
 * v0.2.0: one-shot delta_gru_forward (repack every call).
 * v0.3.0: persistent DeltaGRUHandle + Accelerate vForce gates + compact sparse.
 */
#ifndef DELTA_GRU_H
#define DELTA_GRU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  DELTA_MODE_AUTO = 0,   /* pick dense vs sparse per step by nnz */
  DELTA_MODE_DENSE = 1, /* always dense gemv on delta vector */
  DELTA_MODE_SPARSE = 2 /* always indexed column updates */
} DeltaMode;

/* Gate nonlinearity backend. EXACT = sigmoid/tanh (vForce or scalar).
 * APPROX = soft-sigmoid + Padé tanh — different math; measure accuracy. */
typedef enum {
  DELTA_GATE_EXACT = 0,
  DELTA_GATE_APPROX = 1
} DeltaGateKind;

typedef struct {
  int64_t steps;
  int64_t nz_dx;
  int64_t nz_dh;
  int64_t macs;        /* analytic: nz * 3H */
  int64_t dense_macs;
  int64_t sparse_steps; /* steps that used sparse path */
  int64_t dense_steps;
} DeltaNativeStats;

typedef struct DeltaGRUHandle DeltaGRUHandle;

/* Create persistent handle: packs column-major weights once. NULL on failure.
 * Weights copied; caller may free originals after create. */
DeltaGRUHandle *delta_gru_create(
    int I,
    int H,
    const float *W_ih, /* (3H, I) row-major */
    const float *W_hh, /* (3H, H) */
    const float *b_ih, /* nullable (3H) */
    const float *b_hh  /* nullable (3H) */
);

void delta_gru_free(DeltaGRUHandle *h);

/* Reset recurrent memories (x_hat, h_hat, M_*, h) without re-packing. */
void delta_gru_reset(DeltaGRUHandle *h, const float *h0 /* nullable */);

void delta_gru_set_theta(DeltaGRUHandle *h, float theta_x, float theta_h);
void delta_gru_set_mode(DeltaGRUHandle *h, DeltaMode mode, float sparse_keep_frac);
void delta_gru_set_gate(DeltaGRUHandle *h, DeltaGateKind gate);

/* Run T steps. x: (T, I). out_h: (T, H). h_n: (H). */
int delta_gru_run(
    DeltaGRUHandle *h,
    const float *x,
    int T,
    float *out_h,
    float *h_n,
    DeltaNativeStats *stats /* nullable */
);

/* One-shot convenience (repack each call). Same math as delta_gru_run. */
int delta_gru_forward(
    const float *x,
    int T,
    int I,
    int H,
    float theta_x,
    float theta_h,
    const float *W_ih,
    const float *W_hh,
    const float *b_ih,
    const float *b_hh,
    const float *h0,
    float *out_h,
    float *h_n,
    DeltaNativeStats *stats,
    DeltaMode mode,
    float sparse_keep_frac
);

/* One-shot with explicit gate kind (for approx A/B). */
int delta_gru_forward_ex(
    const float *x,
    int T,
    int I,
    int H,
    float theta_x,
    float theta_h,
    const float *W_ih,
    const float *W_hh,
    const float *b_ih,
    const float *b_hh,
    const float *h0,
    float *out_h,
    float *h_n,
    DeltaNativeStats *stats,
    DeltaMode mode,
    float sparse_keep_frac,
    DeltaGateKind gate
);

/* Dense non-delta GRU (same eqs as nn.GRU). */
int dense_gru_forward(
    const float *x,
    int T,
    int I,
    int H,
    const float *W_ih,
    const float *W_hh,
    const float *b_ih,
    const float *b_hh,
    const float *h0,
    float *out_h,
    float *h_n
);

/* Matvec crossover CSV into out_csv. */
int delta_matvec_crossover(
    int H,
    int N,
    int trials,
    char *out_csv,
    int out_cap
);

#ifdef __cplusplus
}
#endif

#endif /* DELTA_GRU_H */
