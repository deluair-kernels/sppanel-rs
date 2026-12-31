//! Spatial regression on row-major arrays. All indices are zero based.
mod lag;
pub use lag::*;
mod local;
mod panel;
pub use local::*;
pub use panel::*;
pub type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Debug)]
pub struct Weights {
    moments: std::sync::OnceLock<(Vec<f64>, Vec<f64>)>,
    rook: Vec<[u32; 4]>,
    offsets: Vec<usize>,
    col: Vec<usize>,
    value: Vec<f64>,
}
impl Weights {
    /// Nonnegative, zero diagonal. Empty rows remain islands.
    pub fn new(mut rows: Vec<Vec<(usize, f64)>>) -> Result<Self> {
        let n = rows.len();
        if n == 0 {
            return Err("empty graph");
        }
        let mut w = Self {
            moments: Default::default(),
            rook: vec![],
            offsets: vec![0],
            col: vec![],
            value: vec![],
        };
        for (i, row) in rows.iter_mut().enumerate() {
            row.sort_unstable_by_key(|p| p.0);
            let sum: f64 = row.iter().map(|p| p.1).sum();
            if !sum.is_finite() || row.windows(2).any(|p| p[0].0 == p[1].0) {
                return Err("invalid row or duplicate edge");
            }
            for &(j, v) in row.iter() {
                if j >= n || i == j || v <= 0. {
                    return Err("invalid edge");
                }
                w.col.push(j);
                w.value.push(v / sum);
            }
            w.offsets.push(w.col.len());
        }
        if n <= u32::MAX as usize
            && w.offsets.windows(2).all(|r| r[1] - r[0] == 4)
            && w.value.iter().all(|v| *v == 0.25)
        {
            w.rook = w
                .col
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| c.map(|j| j as u32))
                .collect();
            w.col = vec![];
            w.value = vec![];
        }
        Ok(w)
    }
    pub fn size(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Sparse matrix-vector product into caller-owned storage.
    pub fn lag(&self, x: &[f64], out: &mut [f64]) {
        assert_eq!(x.len(), self.size());
        assert_eq!(out.len(), x.len());
        if !self.rook.is_empty() {
            let average = |c: &[u32; 4]| {
                // SAFETY: new validates each column before lossless compaction.
                // The graph is immutable and x has exactly size() elements.
                unsafe {
                    0.25 * (*x.get_unchecked(c[0] as usize)
                        + *x.get_unchecked(c[1] as usize)
                        + *x.get_unchecked(c[2] as usize)
                        + *x.get_unchecked(c[3] as usize))
                }
            };
            let (blocks, tail) = self.rook.as_chunks::<4>();
            let (dest, rest) = out.as_chunks_mut::<4>();
            for (y, c) in dest.iter_mut().zip(blocks) {
                *y = [
                    average(&c[0]),
                    average(&c[1]),
                    average(&c[2]),
                    average(&c[3]),
                ];
            }
            for (y, c) in rest.iter_mut().zip(tail) {
                *y = average(c)
            }
            return;
        }
        for (i, y) in out.iter_mut().enumerate() {
            let a = self.offsets[i];
            let b = self.offsets[i + 1];
            let mut s = 0.;
            for (&j, &w) in self.col[a..b].iter().zip(&self.value[a..b]) {
                s += w * x[j]
            }
            *y = s;
        }
    }
    fn mask(&self, active: &[bool]) -> Self {
        let mut w = Self {
            moments: Default::default(),
            rook: vec![],
            offsets: vec![0],
            col: vec![],
            value: vec![],
        };
        for i in 0..self.size() {
            if active[i] && !self.rook.is_empty() {
                for &j in &self.rook[i] {
                    if active[j as usize] {
                        w.col.push(j as usize);
                        w.value.push(0.25)
                    }
                }
            } else if active[i] {
                for k in self.offsets[i]..self.offsets[i + 1] {
                    if active[self.col[k]] {
                        w.col.push(self.col[k]);
                        w.value.push(self.value[k])
                    }
                }
            }
            w.offsets.push(w.col.len());
        }
        w
    }
}
struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn chol(mut a: Vec<f64>, p: usize) -> Result<Vec<f64>> {
    factor(&mut a, p)?;
    Ok(a)
}
fn factor(a: &mut [f64], p: usize) -> Result<()> {
    for i in 0..p {
        for j in 0..=i {
            let s = a[i * p + j] - dot(&a[i * p..i * p + j], &a[j * p..j * p + j]);
            if !s.is_finite() || (i == j && s <= a[i * p + i].abs() * 1e-13) {
                return Err("singular design or nonpositive information");
            }
            a[i * p + j] = if i == j { s.sqrt() } else { s / a[j * p + j] };
        }
    }
    Ok(())
}
fn solve(l: &[f64], mut b: Vec<f64>) -> Vec<f64> {
    substitute(l, &mut b);
    b
}
fn substitute(l: &[f64], b: &mut [f64]) {
    let p = b.len();
    for i in 0..p {
        b[i] = (b[i] - dot(&l[i * p..i * p + i], &b[..i])) / l[i * p + i]
    }
    for i in (0..p).rev() {
        for j in i + 1..p {
            b[i] -= l[j * p + i] * b[j]
        }
        b[i] /= l[i * p + i]
    }
}
fn minimize(mut a: f64, mut b: f64, f: impl Fn(f64) -> f64) -> f64 {
    let r = (5f64.sqrt() - 1.) / 2.;
    let (mut c, mut d) = (b - r * (b - a), a + r * (b - a));
    let (mut u, mut v) = (f(c), f(d));
    for _ in 0..44 {
        if u < v {
            b = d;
            d = c;
            v = u;
            c = b - r * (b - a);
            u = f(c)
        } else {
            a = c;
            c = d;
            u = v;
            d = a + r * (b - a);
            v = f(d)
        }
    }
    (a + b) / 2.
}

fn rank_check(n: usize, p: usize, entry: impl Fn(usize, usize) -> f64) -> Result<f64> {
    scaled_condition(nalgebra::DMatrix::from_fn(n, p, entry))
}

fn scaled_condition(mut a: nalgebra::DMatrix<f64>) -> Result<f64> {
    if a.ncols() > a.nrows() {
        return Err("more predictors than observations");
    }
    for mut col in a.column_iter_mut() {
        let scale = col.norm();
        if !scale.is_finite() || scale == 0. {
            return Err("zero or overflowing column");
        }
        col /= scale;
    }
    let sv = a
        .try_svd(false, false, 1e-14, 1000)
        .ok_or("SVD failed")?
        .singular_values;
    let condition = sv.max() / sv.min();
    if !condition.is_finite() || condition > 1e6 {
        return Err("rank deficient or ill-conditioned design");
    }
    Ok(condition)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_rows_and_islands() {
        let w = Weights::new(vec![vec![(2, 3.), (1, 1.)], vec![(0, 2.)], vec![]]).unwrap();
        let mut out = [f64::NAN; 3];
        w.lag(&[1., 0., 0.], &mut out);
        assert_eq!(out, [0., 1., 0.]);
        w.lag(&[0., 0., 1.], &mut out);
        assert_eq!(out, [0.75, 0., 0.]);
        assert!(Weights::new(vec![vec![(0, 1.)]]).is_err());
        assert!(Weights::new(vec![vec![(1, 1.), (1, 2.)], vec![]]).is_err());
    }

    #[test]
    fn compact_rows_preserve_tail_and_masked_weights() {
        let w = Weights::new(
            (0..5)
                .map(|i| (0..5).filter(|&j| j != i).map(|j| (j, 1.)).collect())
                .collect(),
        )
        .unwrap();
        let mut out = [0.; 5];
        w.lag(&[1.; 5], &mut out);
        assert_eq!(out, [1.; 5]);
        w.mask(&[true, true, true, true, false])
            .lag(&[1.; 5], &mut out);
        assert_eq!(out, [0.75, 0.75, 0.75, 0.75, 0.]);
    }

    #[test]
    fn inverse_by_cholesky() {
        let a = vec![4., 2., 2., 5.];
        let b = solve(&chol(a, 2).unwrap(), vec![1., 0.]);
        assert_eq!(b, vec![5. / 16., -1. / 8.]);
        assert!(chol(vec![1.; 4], 2).is_err());
    }
}
