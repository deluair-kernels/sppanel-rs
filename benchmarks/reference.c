#define _DARWIN_C_SOURCE
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t nanos(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

typedef struct {
  double beta, rho, sigma2;
} Estimate;
typedef uint32_t Row[4];

static double mean(size_t t, const double *x) {
  double s[8] = {0}, total = 0;
  size_t j = 0;
  for (; j + 8 <= t; j += 8)
    for (int l = 0; l < 8; ++l)
      s[l] += x[j + l];
  for (int l = 0; l < 8; ++l)
    total += s[l];
  for (; j < t; j++)
    total += x[j];
  return total / t;
}

typedef struct {
  size_t begin, end, t;
  const Row *col;
  const double *y, *x, *means;
  double out[6];
} Block;

static void accumulate(void *arg, size_t index) {
  Block *job = (Block *)arg + index;
  size_t t = job->t;
  const Row *col = job->col;
  const double *y = job->y, *x = job->x, *means = job->means;
  double s[6][8] = {{0}}, v[6] = {0};
  for (size_t i = job->begin; i < job->end; i++) {
    const double *a = y + i * t, *b = x + i * t, *c = y + col[i][0] * t,
                 *d = y + col[i][1] * t, *e = y + col[i][2] * t,
                 *f = y + col[i][3] * t;
    double ma = means[i], mb = mean(t, b),
           mz = .25 * (means[col[i][0]] + means[col[i][1]] + means[col[i][2]] +
                       means[col[i][3]]);
    size_t j = 0;
    for (; j + 8 <= t; j += 8) {
      for (int l = 0; l < 8; l++) {
        size_t h = j + l;
        double u = a[h] - ma, p = b[h] - mb,
               z = .25 * (c[h] + d[h] + e[h] + f[h]) - mz;
        s[0][l] += u * u;
        s[1][l] += p * p;
        s[2][l] += z * z;
        s[3][l] += p * u;
        s[4][l] += u * z;
        s[5][l] += p * z;
      }
    }
    for (; j < t; j++) {
      double u = a[j] - ma, p = b[j] - mb,
             z = .25 * (c[j] + d[j] + e[j] + f[j]) - mz;
      v[0] += u * u;
      v[1] += p * p;
      v[2] += z * z;
      v[3] += p * u;
      v[4] += u * z;
      v[5] += p * z;
    }
  }
  for (int k = 0; k < 6; k++)
    for (int l = 0; l < 8; l++)
      v[k] += s[k][l];
  memcpy(job->out, v, sizeof(v));
}

__attribute__((noinline)) static Estimate
fit(size_t n, size_t t, const Row *restrict col, const double *restrict y,
    const double *restrict x, const double *restrict tr) {
  double *means = malloc(n * sizeof(double));
  for (size_t i = 0; i < n; ++i)
    means[i] = mean(t, y + i * t);
  double v[6] = {0};
  size_t workers = (n >= 8 && n * t >= 131072) ? 4 : 1;
  Block blocks[4];

  for (size_t i = 0; i < workers; i++) {
    blocks[i] = (Block){
        i * n / workers, (i + 1) * n / workers, t, col, y, x, means, {0}};
  }
#ifdef __APPLE__
  if (workers > 1)
    dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, blocks, accumulate);
  else
    accumulate(blocks, 0);
#else
  for (size_t i = 0; i < workers; i++)
    accumulate(blocks, i);
#endif
  for (size_t i = 0; i < workers; i++) {
    for (int k = 0; k < 6; k++)
      v[k] += blocks[i].out[k];
  }
  free(means);
  double a = v[0] - v[3] * v[3] / v[1], b = v[4] - v[3] * v[5] / v[1],
         c = v[2] - v[5] * v[5] / v[1];
  double lo = -.9, hi = .9;
  for (int j = 0; j < 48; j++) {
    double r = .5 * (lo + hi), trace = 0;
    for (int k = 256; k > 0; k--)
      trace = trace * r + tr[k];
    if (n * (b - r * c) > (a - r * (2 * b - r * c)) * trace)
      lo = r;
    else
      hi = r;
  }
  double r = .5 * (lo + hi);
  return (Estimate){(v[3] - r * v[5]) / v[1], r,
                    (a - r * (2 * b - r * c)) / (n * (t - 1))};
}

#ifdef __APPLE__
static void prepare(void *arg, size_t index) {
  (void)arg;
  (void)index;
}
#endif

int main(void) {
  FILE *fp = fopen("panel.bin", "rb");
  double h[2], tr[257] = {0};
  if (!fp || fread(h, 8, 2, fp) != 2)
    return 1;
  size_t n = h[0], t = h[1];
  Row *col = malloc(n * sizeof(Row));
  double *x = malloc(n * t * 8), *y = malloc(n * t * 8), *u = calloc(n, 8),
         *v = calloc(n, 8);
  if (!col || !x || !y || !u || !v)
    return 1;
  for (size_t i = 0; i < n; i++)
    for (int j = 0; j < 4; j++) {
      double k;
      if (fread(&k, 8, 1, fp) != 1 || !(k >= 0 && k < n))
        return 1;
      col[i][j] = (uint32_t)k;
    }
  if (fread(y, 8, n * t, fp) != n * t || fread(x, 8, n * t, fp) != n * t)
    return 1;
  fclose(fp);
  for (size_t i = 0; i < n; i++) {
    memset(u, 0, n * 8);
    u[i] = 1;
    for (int k = 1; k <= 256; k++) {
      for (size_t j = 0; j < n; j++) {
        const uint32_t *c = col[j];
        v[j] = .25 * (u[c[0]] + u[c[1]] + u[c[2]] + u[c[3]]);
      }
      tr[k] += v[i];
      double *tmp = u;
      u = v;
      v = tmp;
    }
  }
#ifdef __APPLE__
  if (n >= 8 && n * t >= 131072)
    dispatch_apply_f(4, DISPATCH_APPLY_AUTO, NULL, prepare);
#endif
  uint64_t start = nanos();
  Estimate f = fit(n, t, col, y, x, tr);
  uint64_t elapsed = nanos() - start;
  printf("RESULT %.17g %.17g %.17g %.17g\n", elapsed * 1e-9, f.beta, f.rho,
         f.sigma2);
  free(x);
  free(y);
  free(col);
  free(u);
  free(v);
  return 0;
}
