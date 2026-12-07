/* Dense vs column-skipping matrix-vector for one GRU gate block.
 * Measures ns/timestep across sparsity levels.
 * Build: clang -O2 -o delta_mv delta_mv.c
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* y += W[:, cols] * delta[cols]; W is H x N row-major */
static void dense_update(float *y, const float *W, const float *delta, int H, int N) {
    for (int j = 0; j < N; j++) {
        float d = delta[j];
        if (d == 0.0f) continue; /* still branch for fair-ish */
        const float *col = W + j; /* wrong layout — use row-major W[i*N+j] */
        (void)col;
    }
    for (int i = 0; i < H; i++) {
        float s = y[i];
        const float *row = W + i * N;
        for (int j = 0; j < N; j++) s += row[j] * delta[j];
        y[i] = s;
    }
}

static void sparse_update(float *y, const float *W, const float *delta,
                          const int *nz_idx, int nnz, int H, int N) {
    for (int k = 0; k < nnz; k++) {
        int j = nz_idx[k];
        float d = delta[j];
        for (int i = 0; i < H; i++) y[i] += W[i * N + j] * d;
    }
}

int main(int argc, char **argv) {
    int H = 64, N = 64; /* hidden x hidden for one gate */
    int trials = 20000;
    if (argc > 1) H = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);

    float *W = aligned_alloc(64, sizeof(float) * H * N);
    float *delta = aligned_alloc(64, sizeof(float) * N);
    float *y = aligned_alloc(64, sizeof(float) * H);
    int *nz_idx = aligned_alloc(64, sizeof(int) * N);
    for (int i = 0; i < H * N; i++) W[i] = (float)(i % 97) / 97.0f;

    printf("H=%d N=%d trials=%d\n", H, N, trials);
    printf("sparsity,dense_ns,sparse_ns,speedup\n");

    double sparsities[] = {0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99};
    int ns = sizeof(sparsities) / sizeof(sparsities[0]);
    for (int s = 0; s < ns; s++) {
        double sp = sparsities[s];
        int nnz = (int)((1.0 - sp) * N);
        if (nnz < 0) nnz = 0;
        if (nnz > N) nnz = N;
        memset(delta, 0, sizeof(float) * N);
        for (int k = 0; k < nnz; k++) {
            int j = (k * 7) % N;
            while (delta[j] != 0.0f) j = (j + 1) % N;
            delta[j] = 0.1f * (k + 1);
            nz_idx[k] = j;
        }

        /* dense */
        memset(y, 0, sizeof(float) * H);
        double t0 = now_ns();
        for (int t = 0; t < trials; t++) dense_update(y, W, delta, H, N);
        double dense_ns = (now_ns() - t0) / trials;

        /* sparse */
        memset(y, 0, sizeof(float) * H);
        t0 = now_ns();
        for (int t = 0; t < trials; t++) sparse_update(y, W, delta, nz_idx, nnz, H, N);
        double sparse_ns = (now_ns() - t0) / trials;

        printf("%.2f,%.2f,%.2f,%.3f\n", sp, dense_ns, sparse_ns, dense_ns / sparse_ns);
    }
    free(W); free(delta); free(y); free(nz_idx);
    return 0;
}
