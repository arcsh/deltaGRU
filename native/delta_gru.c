/* Fused DeltaGRU + dense GRU kernels (batch=1, float32).
 * Build: Makefile (clang -O3 -mcpu=native -framework Accelerate).
 *
 * Hot-path wins vs v0.2.0 (measured on Apple Silicon):
 *  - Accelerate vForce vvexpf/vvtanhf for gate nonlinearities (dominates at high Γ)
 *  - Persistent handle: pack weights once, reuse workspace
 *  - Compact (idx,val) sparse columns — no gather from dense delta
 *  - Threshold builds index+val in one pass; pointer-swap hats
 */
#include "delta_gru.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define HAS_ACCELERATE 1
#else
#define HAS_ACCELERATE 0
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define HAS_NEON 1
#else
#define HAS_NEON 0
#endif

#if !HAS_ACCELERATE
static inline float sigmoidf_local(float x) {
  if (x >= 0.0f) {
    float z = expf(-x);
    return 1.0f / (1.0f + z);
  }
  float z = expf(x);
  return z / (1.0f + z);
}
#endif

/* Soft-sigmoid + Padé tanh — APPROX only; not the DeltaGRU definition. */
static inline float sigmoid_approx(float x) {
  return 0.5f * (1.0f + x / (1.0f + fabsf(x)));
}
static inline float tanh_approx(float x) {
  if (x < -4.0f) return -1.0f;
  if (x > 4.0f) return 1.0f;
  float x2 = x * x;
  return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

static double now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static void *xaligned(size_t nbytes) {
  void *p = NULL;
  if (posix_memalign(&p, 64, nbytes) != 0) return NULL;
  return p;
}

/* y += W * delta  (W is H x N row-major). */
static void dense_axpy_matvec(float *y, const float *W, const float *delta, int H, int N) {
#if HAS_ACCELERATE
  cblas_sgemv(CblasRowMajor, CblasNoTrans, H, N, 1.0f, W, N, delta, 1, 1.0f, y, 1);
#else
  for (int i = 0; i < H; i++) {
    float s = y[i];
    const float *row = W + (size_t)i * (size_t)N;
    for (int j = 0; j < N; j++) s += row[j] * delta[j];
    y[i] = s;
  }
#endif
}

/* y += sum_k vals[k] * Wcm[:, idx[k]]; Wcm column-major H x N. */
static void sparse_col_axpy_vals(float *y, const float *Wcm, const float *vals,
                                 const int *idx, int nnz, int H) {
  for (int k = 0; k < nnz; k++) {
    float d = vals[k];
    const float *col = Wcm + (size_t)idx[k] * (size_t)H;
#if HAS_NEON
    float32x4_t vd = vdupq_n_f32(d);
    int i = 0;
    for (; i + 15 < H; i += 16) {
      float32x4_t y0 = vld1q_f32(y + i);
      float32x4_t y1 = vld1q_f32(y + i + 4);
      float32x4_t y2 = vld1q_f32(y + i + 8);
      float32x4_t y3 = vld1q_f32(y + i + 12);
      y0 = vmlaq_f32(y0, vld1q_f32(col + i), vd);
      y1 = vmlaq_f32(y1, vld1q_f32(col + i + 4), vd);
      y2 = vmlaq_f32(y2, vld1q_f32(col + i + 8), vd);
      y3 = vmlaq_f32(y3, vld1q_f32(col + i + 12), vd);
      vst1q_f32(y + i, y0);
      vst1q_f32(y + i + 4, y1);
      vst1q_f32(y + i + 8, y2);
      vst1q_f32(y + i + 12, y3);
    }
    for (; i + 3 < H; i += 4) {
      float32x4_t yy = vld1q_f32(y + i);
      yy = vmlaq_f32(yy, vld1q_f32(col + i), vd);
      vst1q_f32(y + i, yy);
    }
    for (; i < H; i++) y[i] += col[i] * d;
#else
    int i = 0;
    for (; i + 3 < H; i += 4) {
      y[i] += col[i] * d;
      y[i + 1] += col[i + 1] * d;
      y[i + 2] += col[i + 2] * d;
      y[i + 3] += col[i + 3] * d;
    }
    for (; i < H; i++) y[i] += col[i] * d;
#endif
  }
}

static void pack_row_to_colmajor(float *Wcm, const float *W, int H, int N) {
  for (int j = 0; j < N; j++)
    for (int i = 0; i < H; i++)
      Wcm[(size_t)j * (size_t)H + (size_t)i] = W[(size_t)i * (size_t)N + (size_t)j];
}

/* Exact gates via vForce when available; scalar fallback. */
static void apply_gates_exact(float *hout, float *tmp, const float *M_r, const float *M_u,
                              const float *M_xc, const float *M_hc, const float *h, int H) {
#if HAS_ACCELERATE
  float *neg = tmp;
  float *ex = tmp + H;
  float *r = tmp + 2 * H;
  float *u = tmp + 3 * H;
  float *narg = tmp + 4 * H;
  float *n = tmp + 5 * H;
  int nH = H;
  for (int i = 0; i < H; i++) {
    float x = M_r[i];
    if (x > 80.0f) x = 80.0f;
    if (x < -80.0f) x = -80.0f;
    neg[i] = -x;
  }
  vvexpf(ex, neg, &nH);
  for (int i = 0; i < H; i++) r[i] = 1.0f / (1.0f + ex[i]);
  for (int i = 0; i < H; i++) {
    float x = M_u[i];
    if (x > 80.0f) x = 80.0f;
    if (x < -80.0f) x = -80.0f;
    neg[i] = -x;
  }
  vvexpf(ex, neg, &nH);
  for (int i = 0; i < H; i++) u[i] = 1.0f / (1.0f + ex[i]);
  for (int i = 0; i < H; i++) narg[i] = M_xc[i] + r[i] * M_hc[i];
  vvtanhf(n, narg, &nH);
  for (int i = 0; i < H; i++) hout[i] = (1.0f - u[i]) * n[i] + u[i] * h[i];
#else
  (void)tmp;
  for (int i = 0; i < H; i++) {
    float r = sigmoidf_local(M_r[i]);
    float u = sigmoidf_local(M_u[i]);
    float n = tanhf(M_xc[i] + r * M_hc[i]);
    hout[i] = (1.0f - u) * n + u * h[i];
  }
#endif
}

static void apply_gates_approx(float *hout, const float *M_r, const float *M_u,
                               const float *M_xc, const float *M_hc, const float *h, int H) {
  for (int i = 0; i < H; i++) {
    float r = sigmoid_approx(M_r[i]);
    float u = sigmoid_approx(M_u[i]);
    float n = tanh_approx(M_xc[i] + r * M_hc[i]);
    hout[i] = (1.0f - u) * n + u * h[i];
  }
}

struct DeltaGRUHandle {
  int I, H;
  float theta_x, theta_h;
  DeltaMode mode;
  float sparse_keep_frac;
  DeltaGateKind gate;

  /* row-major originals (for dense path) */
  float *W_ih; /* 3H*I */
  float *W_hh; /* 3H*H */

  /* column-major packs */
  float *Wir_cm, *Wiz_cm, *Win_cm;
  float *Whr_cm, *Whz_cm, *Whn_cm;

  float *h;
  float *x_hat_a, *x_hat_b;
  float *h_hat_a, *h_hat_b;
  float *x_hat, *h_hat; /* active */
  float *M_r, *M_u, *M_xc, *M_hc;
  float *dx, *dh;       /* dense delta (dense mode / AUTO fallback) */
  float *dx_val, *dh_val;
  int *idx_x, *idx_h;
  float *gate_tmp; /* 6H */
  float *b_ih, *b_hh;
};

static void init_memories_from_bias(DeltaGRUHandle *h) {
  int H = h->H;
  memset(h->M_r, 0, sizeof(float) * (size_t)H);
  memset(h->M_u, 0, sizeof(float) * (size_t)H);
  memset(h->M_xc, 0, sizeof(float) * (size_t)H);
  memset(h->M_hc, 0, sizeof(float) * (size_t)H);
  if (h->b_ih && h->b_hh) {
    for (int i = 0; i < H; i++) {
      h->M_r[i] = h->b_ih[i] + h->b_hh[i];
      h->M_u[i] = h->b_ih[H + i] + h->b_hh[H + i];
      h->M_xc[i] = h->b_ih[2 * H + i];
      h->M_hc[i] = h->b_hh[2 * H + i];
    }
  } else if (h->b_ih) {
    for (int i = 0; i < H; i++) {
      h->M_r[i] = h->b_ih[i];
      h->M_u[i] = h->b_ih[H + i];
      h->M_xc[i] = h->b_ih[2 * H + i];
    }
  } else if (h->b_hh) {
    for (int i = 0; i < H; i++) {
      h->M_r[i] = h->b_hh[i];
      h->M_u[i] = h->b_hh[H + i];
      h->M_hc[i] = h->b_hh[2 * H + i];
    }
  }
}

DeltaGRUHandle *delta_gru_create(int I, int H, const float *W_ih, const float *W_hh,
                                 const float *b_ih, const float *b_hh) {
  if (I < 1 || H < 1 || !W_ih || !W_hh) return NULL;
  DeltaGRUHandle *h = (DeltaGRUHandle *)calloc(1, sizeof(*h));
  if (!h) return NULL;
  h->I = I;
  h->H = H;
  h->theta_x = 0.0f;
  h->theta_h = 0.0f;
  h->mode = DELTA_MODE_AUTO;
  h->sparse_keep_frac = 0.90f;
  h->gate = DELTA_GATE_EXACT;

  size_t s_ih = (size_t)3 * H * I * sizeof(float);
  size_t s_hh = (size_t)3 * H * H * sizeof(float);
  size_t s_cm_i = (size_t)H * I * sizeof(float);
  size_t s_cm_h = (size_t)H * H * sizeof(float);

  h->W_ih = (float *)xaligned(s_ih);
  h->W_hh = (float *)xaligned(s_hh);
  h->Wir_cm = (float *)xaligned(s_cm_i);
  h->Wiz_cm = (float *)xaligned(s_cm_i);
  h->Win_cm = (float *)xaligned(s_cm_i);
  h->Whr_cm = (float *)xaligned(s_cm_h);
  h->Whz_cm = (float *)xaligned(s_cm_h);
  h->Whn_cm = (float *)xaligned(s_cm_h);
  h->h = (float *)xaligned((size_t)H * sizeof(float));
  h->x_hat_a = (float *)xaligned((size_t)I * sizeof(float));
  h->x_hat_b = (float *)xaligned((size_t)I * sizeof(float));
  h->h_hat_a = (float *)xaligned((size_t)H * sizeof(float));
  h->h_hat_b = (float *)xaligned((size_t)H * sizeof(float));
  h->M_r = (float *)xaligned((size_t)H * sizeof(float));
  h->M_u = (float *)xaligned((size_t)H * sizeof(float));
  h->M_xc = (float *)xaligned((size_t)H * sizeof(float));
  h->M_hc = (float *)xaligned((size_t)H * sizeof(float));
  h->dx = (float *)xaligned((size_t)I * sizeof(float));
  h->dh = (float *)xaligned((size_t)H * sizeof(float));
  h->dx_val = (float *)xaligned((size_t)I * sizeof(float));
  h->dh_val = (float *)xaligned((size_t)H * sizeof(float));
  h->idx_x = (int *)xaligned((size_t)I * sizeof(int));
  h->idx_h = (int *)xaligned((size_t)H * sizeof(int));
  h->gate_tmp = (float *)xaligned((size_t)6 * H * sizeof(float));
  if (b_ih) {
    h->b_ih = (float *)xaligned((size_t)3 * H * sizeof(float));
    if (h->b_ih) memcpy(h->b_ih, b_ih, (size_t)3 * H * sizeof(float));
  }
  if (b_hh) {
    h->b_hh = (float *)xaligned((size_t)3 * H * sizeof(float));
    if (h->b_hh) memcpy(h->b_hh, b_hh, (size_t)3 * H * sizeof(float));
  }

  if (!h->W_ih || !h->W_hh || !h->Wir_cm || !h->Wiz_cm || !h->Win_cm || !h->Whr_cm || !h->Whz_cm ||
      !h->Whn_cm || !h->h || !h->x_hat_a || !h->x_hat_b || !h->h_hat_a || !h->h_hat_b || !h->M_r ||
      !h->M_u || !h->M_xc || !h->M_hc || !h->dx || !h->dh || !h->dx_val || !h->dh_val || !h->idx_x ||
      !h->idx_h || !h->gate_tmp || (b_ih && !h->b_ih) || (b_hh && !h->b_hh)) {
    delta_gru_free(h);
    return NULL;
  }

  memcpy(h->W_ih, W_ih, s_ih);
  memcpy(h->W_hh, W_hh, s_hh);
  pack_row_to_colmajor(h->Wir_cm, h->W_ih, H, I);
  pack_row_to_colmajor(h->Wiz_cm, h->W_ih + H * I, H, I);
  pack_row_to_colmajor(h->Win_cm, h->W_ih + 2 * H * I, H, I);
  pack_row_to_colmajor(h->Whr_cm, h->W_hh, H, H);
  pack_row_to_colmajor(h->Whz_cm, h->W_hh + H * H, H, H);
  pack_row_to_colmajor(h->Whn_cm, h->W_hh + 2 * H * H, H, H);

  delta_gru_reset(h, NULL);
  return h;
}

void delta_gru_free(DeltaGRUHandle *h) {
  if (!h) return;
  free(h->W_ih);
  free(h->W_hh);
  free(h->Wir_cm);
  free(h->Wiz_cm);
  free(h->Win_cm);
  free(h->Whr_cm);
  free(h->Whz_cm);
  free(h->Whn_cm);
  free(h->h);
  free(h->x_hat_a);
  free(h->x_hat_b);
  free(h->h_hat_a);
  free(h->h_hat_b);
  free(h->M_r);
  free(h->M_u);
  free(h->M_xc);
  free(h->M_hc);
  free(h->dx);
  free(h->dh);
  free(h->dx_val);
  free(h->dh_val);
  free(h->idx_x);
  free(h->idx_h);
  free(h->gate_tmp);
  free(h->b_ih);
  free(h->b_hh);
  free(h);
}

void delta_gru_reset(DeltaGRUHandle *h, const float *h0) {
  if (!h) return;
  memset(h->h, 0, sizeof(float) * (size_t)h->H);
  if (h0) memcpy(h->h, h0, sizeof(float) * (size_t)h->H);
  memset(h->x_hat_a, 0, sizeof(float) * (size_t)h->I);
  memset(h->x_hat_b, 0, sizeof(float) * (size_t)h->I);
  memset(h->h_hat_a, 0, sizeof(float) * (size_t)h->H);
  memset(h->h_hat_b, 0, sizeof(float) * (size_t)h->H);
  h->x_hat = h->x_hat_a;
  h->h_hat = h->h_hat_a;
  init_memories_from_bias(h);
}

void delta_gru_set_theta(DeltaGRUHandle *h, float theta_x, float theta_h) {
  if (!h) return;
  h->theta_x = theta_x;
  h->theta_h = theta_h;
}

void delta_gru_set_mode(DeltaGRUHandle *h, DeltaMode mode, float sparse_keep_frac) {
  if (!h) return;
  h->mode = mode;
  h->sparse_keep_frac = (sparse_keep_frac <= 0.0f) ? 0.90f : sparse_keep_frac;
}

void delta_gru_set_gate(DeltaGRUHandle *h, DeltaGateKind gate) {
  if (!h) return;
  h->gate = gate;
}

/* Build compact delta: returns nnz. Writes new hat into hat_new buffer. */
static int threshold_compact(const float *x, const float *x_hat, float theta, int N,
                             int *idx, float *vals, float *hat_new) {
  int nnz = 0;
  if (theta <= 0.0f) {
    for (int i = 0; i < N; i++) {
      float raw = x[i] - x_hat[i];
      if (raw != 0.0f) {
        idx[nnz] = i;
        vals[nnz] = raw;
        nnz++;
      }
      hat_new[i] = x[i];
    }
    return nnz;
  }
  for (int i = 0; i < N; i++) {
    float raw = x[i] - x_hat[i];
    if (fabsf(raw) >= theta) {
      idx[nnz] = i;
      vals[nnz] = raw;
      nnz++;
      hat_new[i] = x[i];
    } else {
      hat_new[i] = x_hat[i];
    }
  }
  return nnz;
}

/* Fill dense delta from compact (for dense gemv path). */
static void scatter_delta(float *dense, int N, const int *idx, const float *vals, int nnz) {
  memset(dense, 0, sizeof(float) * (size_t)N);
  for (int k = 0; k < nnz; k++) dense[idx[k]] = vals[k];
}

int delta_gru_run(DeltaGRUHandle *h, const float *x, int T, float *out_h, float *h_n,
                  DeltaNativeStats *stats) {
  if (!h || !x || !out_h || !h_n || T < 1) return -1;

  int I = h->I, H = h->H;
  const float *W_ir = h->W_ih;
  const float *W_iz = h->W_ih + H * I;
  const float *W_in = h->W_ih + 2 * H * I;
  const float *W_hr = h->W_hh;
  const float *W_hz = h->W_hh + H * H;
  const float *W_hn = h->W_hh + 2 * H * H;

  if (stats) memset(stats, 0, sizeof(*stats));
  int dense_macs_step = 3 * H * (I + H);

  float *x_hat_new = (h->x_hat == h->x_hat_a) ? h->x_hat_b : h->x_hat_a;
  float *h_hat_new = (h->h_hat == h->h_hat_a) ? h->h_hat_b : h->h_hat_a;

  for (int t = 0; t < T; t++) {
    const float *xt = x + (size_t)t * (size_t)I;

    int nnz_x = threshold_compact(xt, h->x_hat, h->theta_x, I, h->idx_x, h->dx_val, x_hat_new);
    int nnz_h = threshold_compact(h->h, h->h_hat, h->theta_h, H, h->idx_h, h->dh_val, h_hat_new);

    int use_sparse;
    if (h->mode == DELTA_MODE_SPARSE)
      use_sparse = 1;
    else if (h->mode == DELTA_MODE_DENSE)
      use_sparse = 0;
    else {
      float keep = (float)(nnz_x + nnz_h) / (float)(I + H);
      use_sparse = (keep < h->sparse_keep_frac) ? 1 : 0;
    }

    if (use_sparse) {
      if (nnz_x) {
        sparse_col_axpy_vals(h->M_r, h->Wir_cm, h->dx_val, h->idx_x, nnz_x, H);
        sparse_col_axpy_vals(h->M_u, h->Wiz_cm, h->dx_val, h->idx_x, nnz_x, H);
        sparse_col_axpy_vals(h->M_xc, h->Win_cm, h->dx_val, h->idx_x, nnz_x, H);
      }
      if (nnz_h) {
        sparse_col_axpy_vals(h->M_r, h->Whr_cm, h->dh_val, h->idx_h, nnz_h, H);
        sparse_col_axpy_vals(h->M_u, h->Whz_cm, h->dh_val, h->idx_h, nnz_h, H);
        sparse_col_axpy_vals(h->M_hc, h->Whn_cm, h->dh_val, h->idx_h, nnz_h, H);
      }
      if (stats) stats->sparse_steps++;
    } else {
      scatter_delta(h->dx, I, h->idx_x, h->dx_val, nnz_x);
      scatter_delta(h->dh, H, h->idx_h, h->dh_val, nnz_h);
      dense_axpy_matvec(h->M_r, W_ir, h->dx, H, I);
      dense_axpy_matvec(h->M_u, W_iz, h->dx, H, I);
      dense_axpy_matvec(h->M_xc, W_in, h->dx, H, I);
      dense_axpy_matvec(h->M_r, W_hr, h->dh, H, H);
      dense_axpy_matvec(h->M_u, W_hz, h->dh, H, H);
      dense_axpy_matvec(h->M_hc, W_hn, h->dh, H, H);
      if (stats) stats->dense_steps++;
    }

    float *hout = out_h + (size_t)t * (size_t)H;
    if (h->gate == DELTA_GATE_APPROX)
      apply_gates_approx(hout, h->M_r, h->M_u, h->M_xc, h->M_hc, h->h, H);
    else
      apply_gates_exact(hout, h->gate_tmp, h->M_r, h->M_u, h->M_xc, h->M_hc, h->h, H);

    memcpy(h->h, hout, sizeof(float) * (size_t)H);
    /* swap hat pointers */
    h->x_hat = x_hat_new;
    h->h_hat = h_hat_new;
    x_hat_new = (h->x_hat == h->x_hat_a) ? h->x_hat_b : h->x_hat_a;
    h_hat_new = (h->h_hat == h->h_hat_a) ? h->h_hat_b : h->h_hat_a;

    if (stats) {
      stats->steps++;
      stats->nz_dx += nnz_x;
      stats->nz_dh += nnz_h;
      stats->macs += (int64_t)nnz_x * 3 * H + (int64_t)nnz_h * 3 * H;
      stats->dense_macs += dense_macs_step;
    }
  }

  memcpy(h_n, h->h, sizeof(float) * (size_t)H);
  return 0;
}

int delta_gru_forward_ex(const float *x, int T, int I, int H, float theta_x, float theta_h,
                         const float *W_ih, const float *W_hh, const float *b_ih, const float *b_hh,
                         const float *h0, float *out_h, float *h_n, DeltaNativeStats *stats,
                         DeltaMode mode, float sparse_keep_frac, DeltaGateKind gate) {
  DeltaGRUHandle *h = delta_gru_create(I, H, W_ih, W_hh, b_ih, b_hh);
  if (!h) return -2;
  delta_gru_set_theta(h, theta_x, theta_h);
  delta_gru_set_mode(h, mode, sparse_keep_frac);
  delta_gru_set_gate(h, gate);
  if (h0) delta_gru_reset(h, h0);
  int rc = delta_gru_run(h, x, T, out_h, h_n, stats);
  delta_gru_free(h);
  return rc;
}

int delta_gru_forward(const float *x, int T, int I, int H, float theta_x, float theta_h,
                      const float *W_ih, const float *W_hh, const float *b_ih, const float *b_hh,
                      const float *h0, float *out_h, float *h_n, DeltaNativeStats *stats,
                      DeltaMode mode, float sparse_keep_frac) {
  return delta_gru_forward_ex(x, T, I, H, theta_x, theta_h, W_ih, W_hh, b_ih, b_hh, h0, out_h, h_n,
                              stats, mode, sparse_keep_frac, DELTA_GATE_EXACT);
}

int dense_gru_forward(const float *x, int T, int I, int H, const float *W_ih, const float *W_hh,
                      const float *b_ih, const float *b_hh, const float *h0, float *out_h,
                      float *h_n) {
  if (!x || !W_ih || !W_hh || !out_h || !h_n || T < 1 || I < 1 || H < 1) return -1;

  float *h = (float *)calloc((size_t)H, sizeof(float));
  float *buf = (float *)malloc(sizeof(float) * (size_t)(6 * H));
  float *gate_tmp = (float *)malloc(sizeof(float) * (size_t)(6 * H));
  if (!h || !buf || !gate_tmp) {
    free(h);
    free(buf);
    free(gate_tmp);
    return -2;
  }
  if (h0) memcpy(h, h0, sizeof(float) * (size_t)H);

  const float *W_ir = W_ih;
  const float *W_iz = W_ih + H * I;
  const float *W_in = W_ih + 2 * H * I;
  const float *W_hr = W_hh;
  const float *W_hz = W_hh + H * H;
  const float *W_hn = W_hh + 2 * H * H;

  for (int t = 0; t < T; t++) {
    const float *xt = x + (size_t)t * (size_t)I;
    float *ri = buf;
    float *ui = buf + H;
    float *ni = buf + 2 * H;
    float *rh = buf + 3 * H;
    float *uh = buf + 4 * H;
    float *nh = buf + 5 * H;

    memset(buf, 0, sizeof(float) * (size_t)(6 * H));
    dense_axpy_matvec(ri, W_ir, xt, H, I);
    dense_axpy_matvec(ui, W_iz, xt, H, I);
    dense_axpy_matvec(ni, W_in, xt, H, I);
    dense_axpy_matvec(rh, W_hr, h, H, H);
    dense_axpy_matvec(uh, W_hz, h, H, H);
    dense_axpy_matvec(nh, W_hn, h, H, H);

    if (b_ih) {
      for (int i = 0; i < H; i++) {
        ri[i] += b_ih[i];
        ui[i] += b_ih[H + i];
        ni[i] += b_ih[2 * H + i];
      }
    }
    if (b_hh) {
      for (int i = 0; i < H; i++) {
        rh[i] += b_hh[i];
        uh[i] += b_hh[H + i];
        nh[i] += b_hh[2 * H + i];
      }
    }

    /* Fuse into M_r = ri+rh etc then vForce gates */
    for (int i = 0; i < H; i++) {
      ri[i] += rh[i];
      ui[i] += uh[i];
      /* ni stays; nh used as M_hc; store M_xc=ni, M_hc=nh */
    }
    float *hout = out_h + (size_t)t * (size_t)H;
    /* n = tanh(ni + r*nh); use ri as M_r, ui as M_u, ni as M_xc, nh as M_hc */
    apply_gates_exact(hout, gate_tmp, ri, ui, ni, nh, h, H);
    memcpy(h, hout, sizeof(float) * (size_t)H);
  }
  memcpy(h_n, h, sizeof(float) * (size_t)H);
  free(buf);
  free(gate_tmp);
  free(h);
  return 0;
}

int delta_matvec_crossover(int H, int N, int trials, char *out_csv, int out_cap) {
  if (!out_csv || out_cap < 64 || H < 1 || N < 1 || trials < 1) return -1;
  float *W = (float *)xaligned(sizeof(float) * (size_t)H * (size_t)N);
  float *Wcm = (float *)xaligned(sizeof(float) * (size_t)H * (size_t)N);
  float *delta = (float *)xaligned(sizeof(float) * (size_t)N);
  float *vals = (float *)xaligned(sizeof(float) * (size_t)N);
  float *y = (float *)xaligned(sizeof(float) * (size_t)H);
  int *idx = (int *)xaligned(sizeof(int) * (size_t)N);
  if (!W || !Wcm || !delta || !vals || !y || !idx) {
    free(W);
    free(Wcm);
    free(delta);
    free(vals);
    free(y);
    free(idx);
    return -2;
  }
  for (int i = 0; i < H * N; i++) W[i] = (float)(i % 97) / 97.0f;
  pack_row_to_colmajor(Wcm, W, H, N);

  int pos = 0;
  pos += snprintf(out_csv + pos, (size_t)(out_cap - pos), "keep_frac,dense_ns,sparse_ns,speedup\n");

  double keeps[] = {1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02};
  int nk = (int)(sizeof(keeps) / sizeof(keeps[0]));
  for (int s = 0; s < nk && pos < out_cap - 80; s++) {
    int nnz = (int)(keeps[s] * N + 0.5);
    if (nnz < 0) nnz = 0;
    if (nnz > N) nnz = N;
    memset(delta, 0, sizeof(float) * (size_t)N);
    for (int k = 0; k < nnz; k++) {
      int j = (k * 7) % N;
      while (delta[j] != 0.0f) j = (j + 1) % N;
      delta[j] = 0.1f * (k + 1);
      idx[k] = j;
      vals[k] = delta[j];
    }
    memset(y, 0, sizeof(float) * (size_t)H);
    double t0 = now_ns();
    for (int t = 0; t < trials; t++) dense_axpy_matvec(y, W, delta, H, N);
    double dense_ns = (now_ns() - t0) / trials;

    memset(y, 0, sizeof(float) * (size_t)H);
    t0 = now_ns();
    for (int t = 0; t < trials; t++) sparse_col_axpy_vals(y, Wcm, vals, idx, nnz, H);
    double sparse_ns = (now_ns() - t0) / trials;

    pos += snprintf(out_csv + pos, (size_t)(out_cap - pos), "%.4f,%.2f,%.2f,%.4f\n", keeps[s],
                    dense_ns, sparse_ns, dense_ns / (sparse_ns > 0 ? sparse_ns : 1e-9));
  }
  free(W);
  free(Wcm);
  free(delta);
  free(vals);
  free(y);
  free(idx);
  return 0;
}
