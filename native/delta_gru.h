/* Native DeltaGRU (batch=1) for Apple Silicon.
 * Matches src/delta_gru.py EdgeDRNN-style memories at float32.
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

typedef struct {
  int64_t steps;
  int64_t nz_dx;
  int64_t nz_dh;
  int64_t macs;        /* analytic: nz * 3H */
  int64_t dense_macs;
  int64_t sparse_steps; /* steps that used sparse path */
  int64_t dense_steps;
} DeltaNativeStats;

/* Weights: PyTorch layout, row-major contiguous.
 *   W_ih: (3H, I), W_hh: (3H, H), bias nullable (3H each).
 * x: (T, I) row-major. out_h: (T, H). h0 nullable (H) zeros if NULL.
 * Returns 0 on success.
 */
int delta_gru_forward(
    const float *x,
    int T,
    int I,
    int H,
    float theta_x,
    float theta_h,
    const float *W_ih,
    const float *W_hh,
    const float *b_ih, /* nullable */
    const float *b_hh, /* nullable */
    const float *h0,   /* nullable */
    float *out_h,      /* T*H */
    float *h_n,        /* H */
    DeltaNativeStats *stats, /* nullable */
    DeltaMode mode,
    float sparse_keep_frac /* AUTO: use sparse if (nnz_x+nnz_h)/(I+H) < this */
);

/* Dense non-delta GRU (same eqs as nn.GRU), for native baseline timing. */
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

/* Calibrate: time dense vs sparse matvec over keep fractions; write CSV-ish
 * lines to out_csv (caller-owned buffer). Returns lines written. */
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
