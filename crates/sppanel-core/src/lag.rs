use super::*;

/// Balanced one-regressor SAR, conditional on the supplied design.
/// Each unit occupies a contiguous time series. The graph is reusable across fits.
pub struct LagPlan<'a> {
    w: &'a Weights,
    traces: Vec<f64>,
}

#[derive(Debug)]
pub struct LagEstimate {
    pub beta: f64,
    pub rho: f64,
    pub sigma2: f64,
}

impl<'a> LagPlan<'a> {
    pub fn new(w: &'a Weights) -> Self {
        Self {
            w,
            traces: panel::traces(w, &vec![1.; w.size()]),
        }
    }

    /// Start the shared Rayon pool before latency-sensitive calls.
    pub fn prepare_parallel(&self) {
        rayon::broadcast(|_| ());
    }

    pub fn fit(&self, y: &[f64], x: &[f64]) -> Result<LagEstimate> {
        let n = self.w.size();
        let t = y.len() / n;
        if t < 2 || y.len() != x.len() || t * n != y.len() || n * (t - 1) <= 2 {
            return Err("invalid balanced panel");
        }
        let block = |range: std::ops::Range<usize>| {
            let mut sums = [[0.; 4]; 6];
            let mut rest = [0.; 6];

            let mut tmp = vec![0.; if self.w.rook.is_empty() { t } else { 0 }];
            for i in range {
                let row = |j: usize| &y[j * t..(j + 1) * t];
                let a = row(i);
                let b = &x[i * t..(i + 1) * t];

                let ma = a[0];
                let mb = b[0];
                if self.w.rook.is_empty() {
                    tmp.fill(0.);
                    for k in self.w.offsets[i]..self.w.offsets[i + 1] {
                        let weight = self.w.value[k];
                        for (v, z) in tmp.iter_mut().zip(row(self.w.col[k])) {
                            *v += weight * z;
                        }
                    }
                    let mz = tmp[0];
                    accumulate(a, b, ma, mb, |j| tmp[j] - mz, &mut sums, &mut rest);
                } else {
                    let [c, d, e, f] = self.w.rook[i].map(|j| row(j as usize));
                    let mz = 0.25 * (c[0] + d[0] + e[0] + f[0]);
                    accumulate(
                        a,
                        b,
                        ma,
                        mb,
                        |j| 0.25 * (c[j] + d[j] + e[j] + f[j]) - mz,
                        &mut sums,
                        &mut rest,
                    );
                }
            }
            for (r, s) in rest.iter_mut().zip(sums) {
                *r += s.iter().sum::<f64>();
            }
            rest
        };
        let rest = if n >= 8 && y.len() >= 131072 {
            let split = |i: usize| block(i * n / 4..(i + 1) * n / 4);
            let ((mut total, b), (c, d)) = rayon::join(
                || rayon::join(|| split(0), || split(1)),
                || rayon::join(|| split(2), || split(3)),
            );
            for i in 0..6 {
                total[i] += b[i] + c[i] + d[i];
            }
            total
        } else {
            block(0..n)
        };
        let [yy, xx, zz, xy, yz, xz] = rest;
        if xx <= 0. || !rest.iter().all(|v| v.is_finite()) {
            return Err("invalid or constant regressor");
        }
        let (a, b, c) = (yy - xy * xy / xx, yz - xy * xz / xx, zz - xz * xz / xx);
        if a <= yy * 1e-13 || c <= zz * 1e-13 || a * c - b * b <= 1e-13 * a * c {
            return Err("degenerate lag profile");
        }
        let rho = panel::lag_root(a, b, c, &self.traces, n as f64)?;
        Ok(LagEstimate {
            beta: (xy - rho * xz) / xx,
            rho,
            sigma2: (a - rho * (2. * b - rho * c)) / (n * (t - 1)) as f64,
        })
    }
}

#[inline]
fn products(y: f64, x: f64, z: f64) -> [f64; 6] {
    [y * y, x * x, z * z, x * y, y * z, x * z]
}

#[inline]
fn accumulate(
    a: &[f64],
    b: &[f64],
    ma: f64,
    mb: f64,
    z: impl Fn(usize) -> f64,
    sums: &mut [[f64; 4]; 6],
    rest: &mut [f64; 6],
) {
    // Shift by the first observation, then remove the small remaining means
    // from the cross-products. No second pass over the neighbor time series.
    let mut totals = [[0.; 4]; 3];
    let end = a.len() / 4 * 4;
    for i in (0..end).step_by(4) {
        for j in 0..4 {
            let (y, x, w) = (a[i + j] - ma, b[i + j] - mb, z(i + j));
            totals[0][j] += y;
            totals[1][j] += x;
            totals[2][j] += w;
            sums[0][j] = y.mul_add(y, sums[0][j]);
            sums[1][j] = x.mul_add(x, sums[1][j]);
            sums[2][j] = w.mul_add(w, sums[2][j]);
            sums[3][j] = x.mul_add(y, sums[3][j]);
            sums[4][j] = y.mul_add(w, sums[4][j]);
            sums[5][j] = x.mul_add(w, sums[5][j]);
        }
    }
    let [mut sy, mut sx, mut sz] = totals.map(|r| r.iter().sum::<f64>());
    for i in end..a.len() {
        sy += a[i] - ma;
        sx += b[i] - mb;
        sz += z(i);
        let v = products(a[i] - ma, b[i] - mb, z(i));
        for k in 0..6 {
            rest[k] += v[k];
        }
    }
    for (r, correction) in rest.iter_mut().zip(products(sy, sx, sz)) {
        *r -= correction / a.len() as f64;
    }
}
