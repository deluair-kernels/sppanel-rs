#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { D = 128, N = D * D };
static double x[N], y[N];
static size_t col[4*N];

static int cmp(const void *a, const void *b) {
    return (int)*(const size_t*)a - (int)*(const size_t*)b;
}

static uint64_t nanos(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

/* Same constant-degree specialization as Weights::lag. */
__attribute__((noinline))
void lag(size_t n, const size_t *c, const double *a, double *b) {
    for (size_t i = 0; i < n; i++, c += 4)
        b[i] = 0.25 * (a[c[0]] + a[c[1]] + a[c[2]] + a[c[3]]);
}

int main(void) {
    for (size_t i = 0; i < N; i++) {
        size_t *p = col + 4*i;
        p[0] = (i+N-D)%N;
        p[1] = i/D*D + (i+1)%D;
        p[2] = (i+D)%N;
        p[3] = i/D*D + (i+D-1)%D;
        qsort(p, 4, sizeof(size_t), cmp);
    }
    for (int run = 0; run < 10; run++) {
        double *a = x, *b = y;
        memset(x, 0, sizeof x);
        x[0] = 1;
        uint64_t t = nanos();
        for (int k = 0; k < 24; k++) {
            lag(N, col, a, b);
            double *tmp = a;
            a = b;
            b = tmp;
        }
        uint64_t dt = nanos() - t;
        if (run) printf("%llu %.17e\n", (unsigned long long)dt, a[0]);
    }
    return 0;
}
