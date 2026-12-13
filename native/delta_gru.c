/* Fused DeltaGRU + dense GRU kernels (batch=1, float32).
 * Build: see Makefile (clang -O3 -framework Accelerate).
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

static inline float sigmoidf_local(float x) {
  if (x >= 0.0f) {
    float z = expf(-x);
    return 1.0f / (1.0f + z);
  }
  float z = expf(x);
  return z / (1.0f + z);
}

static double now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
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

/* y += sum_k delta[idx[k]] * Wcm[:, idx[k]]; Wcm[j*H+i] = W[i,j]. */
static void sparse_col_axpy_cm(float *y, const float *Wcm, const float *delta,
                               const int *idx, int nnz, int H) {
  for (int k = 0; k < nnz; k++) {
    int j = idx[k];
    float d = delta[j];
    const float *col = Wcm + (size_t)j * (size_t)H;
    int i = 0;
    for (; i + 3 < H; i += 4) {
      y[i] += col[i] * d;
      y[i + 1] += col[i + 1] * d;
      y[i + 2] += col[i + 2] * d;
      y[i + 3] += col[i + 3] * d;
    }
    for (; i < H; i++) y[i] += col[i] * d;
  }
}

static void pack_row_to_colmajor(float *Wcm, const float *W, int H, int N) {
  for (int j = 0; j < N; j++)
    for (int i = 0; i < H; i++)
      Wcm[(size_t)j * (size_t)H + (size_t)i] = W[(size_t)i * (size_t)N + (size_t)j];
}

static void threshold_delta(const float *x, const float *x_hat, float theta,
                            float *delta, float *x_hat_new, int N) {
  if (theta <= 0.0f) {
    for (int i = 0; i < N; i++) {
      delta[i] = x[i] - x_hat[i];
      x_hat_new[i] = x[i];
    }
    return;
  }
  for (int i = 0; i < N; i++) {
    float raw = x[i] - x_hat[i];
    if (fabsf(raw) >= theta) {
      delta[i] = raw;
      x_hat_new[i] = x[i];
    } else {
      delta[i] = 0.0f;
      x_hat_new[i] = x_hat[i];
    }
  }
}

int dense_gru_forward(
    const float *x, int T, int I, int H,
    const float *W_ih, const float *W_hh,
    const float *b_ih, const float *b_hh,
    const float *h0, float *out_h, float *h_n) {
  if (!x || !W_ih || !W_hh || !out_h || !h_n || T < 1 || I < 1 || H < 1) return -1;

  float *h = (float *)calloc((size_t)H, sizeof(float));
  float *buf = (float *)malloc(sizeof(float) * (size_t)(6 * H));
  if (!h || !buf) {
    free(h);
    free(buf);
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

    float *hout = out_h + (size_t)t * (size_t)H;
    for (int i = 0; i < H; i++) {
      float r = sigmoidf_local(ri[i] + rh[i]);
      float u = sigmoidf_local(ui[i] + uh[i]);
      float n = tanhf(ni[i] + r * nh[i]);
      hout[i] = (1.0f - u) * n + u * h[i];
    }
    memcpy(h, hout, sizeof(float) * (size_t)H);
  }
  memcpy(h_n, h, sizeof(float) * (size_t)H);
  free(buf);
  free(h);
  return 0;
}

int delta_gru_forward(
    const float *x, int T, int I, int H,
    float theta_x, float theta_h,
    const float *W_ih, const float *W_hh,
    const float *b_ih, const float *b_hh,
    const float *h0,
    float *out_h, float *h_n,
    DeltaNativeStats *stats,
    DeltaMode mode,
    float sparse_keep_frac) {
  if (!x || !W_ih || !W_hh || !out_h || !h_n || T < 1 || I < 1 || H < 1) return -1;
  /* Default: prefer sparse unless nearly dense. Empirically, contiguous
   * column updates beat Accelerate gemv on small H even at moderate keep. */
  if (sparse_keep_frac <= 0.0f) sparse_keep_frac = 0.90f;

  const float *W_ir = W_ih;
  const float *W_iz = W_ih + H * I;
  const float *W_in = W_ih + 2 * H * I;
  const float *W_hr = W_hh;
  const float *W_hz = W_hh + H * H;
  const float *W_hn = W_hh + 2 * H * H;

  float *Wir_cm = (float *)malloc(sizeof(float) * (size_t)H * (size_t)I);
  float *Wiz_cm = (float *)malloc(sizeof(float) * (size_t)H * (size_t)I);
  float *Win_cm = (float *)malloc(sizeof(float) * (size_t)H * (size_t)I);
  float *Whr_cm = (float *)malloc(sizeof(float) * (size_t)H * (size_t)H);
  float *Whz_cm = (float *)malloc(sizeof(float) * (size_t)H * (size_t)H);
  float *Whn_cm = (float *)malloc(sizeof(float) * (size_t)H * (size_t)H);

  float *h = (float *)calloc((size_t)H, sizeof(float));
  float *x_hat = (float *)calloc((size_t)I, sizeof(float));
  float *h_hat = (float *)calloc((size_t)H, sizeof(float));
  float *M_r = (float *)calloc((size_t)H, sizeof(float));
  float *M_u = (float *)calloc((size_t)H, sizeof(float));
  float *M_xc = (float *)calloc((size_t)H, sizeof(float));
  float *M_hc = (float *)calloc((size_t)H, sizeof(float));

  float *dx = (float *)malloc(sizeof(float) * (size_t)I);
  float *dh = (float *)malloc(sizeof(float) * (size_t)H);
  float *x_hat_new = (float *)malloc(sizeof(float) * (size_t)I);
  float *h_hat_new = (float *)malloc(sizeof(float) * (size_t)H);
  int *idx_x = (int *)malloc(sizeof(int) * (size_t)I);
  int *idx_h = (int *)malloc(sizeof(int) * (size_t)H);

  if (!Wir_cm || !Wiz_cm || !Win_cm || !Whr_cm || !Whz_cm || !Whn_cm || !h || !x_hat ||
      !h_hat || !M_r || !M_u || !M_xc || !M_hc || !dx || !dh || !x_hat_new || !h_hat_new ||
      !idx_x || !idx_h) {
    free(Wir_cm); free(Wiz_cm); free(Win_cm);
    free(Whr_cm); free(Whz_cm); free(Whn_cm);
    free(h); free(x_hat); free(h_hat);
    free(M_r); free(M_u); free(M_xc); free(M_hc);
    free(dx); free(dh); free(x_hat_new); free(h_hat_new);
    free(idx_x); free(idx_h);
    return -2;
  }

  pack_row_to_colmajor(Wir_cm, W_ir, H, I);
  pack_row_to_colmajor(Wiz_cm, W_iz, H, I);
  pack_row_to_colmajor(Win_cm, W_in, H, I);
  pack_row_to_colmajor(Whr_cm, W_hr, H, H);
  pack_row_to_colmajor(Whz_cm, W_hz, H, H);
  pack_row_to_colmajor(Whn_cm, W_hn, H, H);

  if (h0) memcpy(h, h0, sizeof(float) * (size_t)H);

  if (b_ih && b_hh) {
    for (int i = 0; i < H; i++) {
      M_r[i] = b_ih[i] + b_hh[i];
      M_u[i] = b_ih[H + i] + b_hh[H + i];
      M_xc[i] = b_ih[2 * H + i];
      M_hc[i] = b_hh[2 * H + i];
    }
  } else if (b_ih) {
    for (int i = 0; i < H; i++) {
      M_r[i] = b_ih[i];
      M_u[i] = b_ih[H + i];
      M_xc[i] = b_ih[2 * H + i];
      M_hc[i] = 0.0f;
    }
  } else if (b_hh) {
    for (int i = 0; i < H; i++) {
      M_r[i] = b_hh[i];
      M_u[i] = b_hh[H + i];
      M_xc[i] = 0.0f;
      M_hc[i] = b_hh[2 * H + i];
    }
  }

  if (stats) memset(stats, 0, sizeof(*stats));
  int dense_macs_step = 3 * H * (I + H);

  for (int t = 0; t < T; t++) {
    const float *xt = x + (size_t)t * (size_t)I;
    threshold_delta(xt, x_hat, theta_x, dx, x_hat_new, I);
    threshold_delta(h, h_hat, theta_h, dh, h_hat_new, H);

    int nnz_x = 0, nnz_h = 0;
    for (int j = 0; j < I; j++)
      if (dx[j] != 0.0f) idx_x[nnz_x++] = j;
    for (int j = 0; j < H; j++)
      if (dh[j] != 0.0f) idx_h[nnz_h++] = j;

    int use_sparse;
    if (mode == DELTA_MODE_SPARSE)
      use_sparse = 1;
    else if (mode == DELTA_MODE_DENSE)
      use_sparse = 0;
    else {
      float keep = (float)(nnz_x + nnz_h) / (float)(I + H);
      use_sparse = (keep < sparse_keep_frac) ? 1 : 0;
    }

    if (use_sparse) {
      if (nnz_x) {
        sparse_col_axpy_cm(M_r, Wir_cm, dx, idx_x, nnz_x, H);
        sparse_col_axpy_cm(M_u, Wiz_cm, dx, idx_x, nnz_x, H);
        sparse_col_axpy_cm(M_xc, Win_cm, dx, idx_x, nnz_x, H);
      }
      if (nnz_h) {
        sparse_col_axpy_cm(M_r, Whr_cm, dh, idx_h, nnz_h, H);
        sparse_col_axpy_cm(M_u, Whz_cm, dh, idx_h, nnz_h, H);
        sparse_col_axpy_cm(M_hc, Whn_cm, dh, idx_h, nnz_h, H);
      }
      if (stats) stats->sparse_steps++;
    } else {
      dense_axpy_matvec(M_r, W_ir, dx, H, I);
      dense_axpy_matvec(M_u, W_iz, dx, H, I);
      dense_axpy_matvec(M_xc, W_in, dx, H, I);
      dense_axpy_matvec(M_r, W_hr, dh, H, H);
      dense_axpy_matvec(M_u, W_hz, dh, H, H);
      dense_axpy_matvec(M_hc, W_hn, dh, H, H);
      if (stats) stats->dense_steps++;
    }

    float *hout = out_h + (size_t)t * (size_t)H;
    for (int i = 0; i < H; i++) {
      float r = sigmoidf_local(M_r[i]);
      float u = sigmoidf_local(M_u[i]);
      float n = tanhf(M_xc[i] + r * M_hc[i]);
      hout[i] = (1.0f - u) * n + u * h[i];
    }

    memcpy(h, hout, sizeof(float) * (size_t)H);
    memcpy(x_hat, x_hat_new, sizeof(float) * (size_t)I);
    memcpy(h_hat, h_hat_new, sizeof(float) * (size_t)H);

    if (stats) {
      stats->steps++;
      stats->nz_dx += nnz_x;
      stats->nz_dh += nnz_h;
      stats->macs += (int64_t)nnz_x * 3 * H + (int64_t)nnz_h * 3 * H;
      stats->dense_macs += dense_macs_step;
    }
  }

  memcpy(h_n, h, sizeof(float) * (size_t)H);

  free(Wir_cm); free(Wiz_cm); free(Win_cm);
  free(Whr_cm); free(Whz_cm); free(Whn_cm);
  free(h); free(x_hat); free(h_hat);
  free(M_r); free(M_u); free(M_xc); free(M_hc);
  free(dx); free(dh); free(x_hat_new); free(h_hat_new);
  free(idx_x); free(idx_h);
  return 0;
}

int delta_matvec_crossover(int H, int N, int trials, char *out_csv, int out_cap) {
  if (!out_csv || out_cap < 64 || H < 1 || N < 1 || trials < 1) return -1;
  float *W = (float *)aligned_alloc(64, sizeof(float) * (size_t)H * (size_t)N);
  float *Wcm = (float *)aligned_alloc(64, sizeof(float) * (size_t)H * (size_t)N);
  float *delta = (float *)aligned_alloc(64, sizeof(float) * (size_t)N);
  float *y = (float *)aligned_alloc(64, sizeof(float) * (size_t)H);
  int *idx = (int *)aligned_alloc(64, sizeof(int) * (size_t)N);
  if (!W || !Wcm || !delta || !y || !idx) {
    free(W); free(Wcm); free(delta); free(y); free(idx);
    return -2;
  }
  for (int i = 0; i < H * N; i++) W[i] = (float)(i % 97) / 97.0f;
  pack_row_to_colmajor(Wcm, W, H, N);

  int pos = 0;
  pos += snprintf(out_csv + pos, (size_t)(out_cap - pos),
                  "keep_frac,dense_ns,sparse_ns,speedup\n");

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
    }
    memset(y, 0, sizeof(float) * (size_t)H);
    double t0 = now_ns();
    for (int t = 0; t < trials; t++) dense_axpy_matvec(y, W, delta, H, N);
    double dense_ns = (now_ns() - t0) / trials;

    memset(y, 0, sizeof(float) * (size_t)H);
    t0 = now_ns();
    for (int t = 0; t < trials; t++) sparse_col_axpy_cm(y, Wcm, delta, idx, nnz, H);
    double sparse_ns = (now_ns() - t0) / trials;

    pos += snprintf(out_csv + pos, (size_t)(out_cap - pos), "%.4f,%.2f,%.2f,%.4f\n",
                    keeps[s], dense_ns, sparse_ns,
                    dense_ns / (sparse_ns > 0 ? sparse_ns : 1e-9));
  }
  free(W); free(Wcm); free(delta); free(y); free(idx);
  return 0;
}
