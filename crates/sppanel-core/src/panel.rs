use super::*;
mod inference;
pub use inference::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Model {
    Lag,
    Durbin,
    Error,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Effects {
    Fixed,
    Random,
}
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub model: Model,
    pub effects: Effects,
    pub dynamic: bool,
}
/// Rows are time-major, with complete missing rows indicated by NaN in y.
pub struct Panel<'a> {
    pub w: &'a Weights,
    pub y: &'a [f64],
    pub x: &'a [f64],
    pub p: usize,
}
#[derive(Debug)]
pub struct Fit {
    pub spec: Spec,
    pub p: usize,
    pub observations: usize,
    pub balanced: bool,
    pub raw: Vec<f64>,
    pub coef: Vec<f64>,
    pub covariance: Vec<f64>,
    pub sigma2: f64,
    pub variance_ratio: f64,
    pub condition_number: f64,
    pub log_likelihood: f64,
}
const ORDER: usize = 256;
/// Weighted traces of powers. Basis vectors give exact diagonals on small graphs.
pub(super) fn traces(w: &Weights, weights: &[f64]) -> Vec<f64> {
    let n = w.size();
    let exact = n <= 128;
    let runs = if exact { n } else { 64 };
    let mut rng = Rng(12345);
    let mut m = vec![0.; ORDER + 1];
    let mut a = vec![0.; n];
    let mut b = a.clone();
    let mut z = a.clone();
    for r in 0..runs {
        if exact {
            a.fill(0.);
            a[r] = 1.
        } else {
            for v in &mut a {
                *v = if rng.uniform() < 0.5 { -1. } else { 1. }
            }
        }
        for i in 0..n {
            z[i] = a[i] * weights[i]
        }
        for v in &mut m {
            *v += if exact {
                a[r] * weights[r]
            } else {
                dot(&a, &z) / runs as f64
            };
            w.lag(&a, &mut b);
            std::mem::swap(&mut a, &mut b);
        }
    }
    m[1] = 0.;
    m
}
fn series(m: &[f64], r: f64) -> f64 {
    m.iter().rev().fold(0_f64, |s, x| s.mul_add(r, *x))
}
fn logdet(m: &[f64], r: f64) -> f64 {
    -r * (1..m.len()).rev().fold(0., |s, k| s * r + m[k] / k as f64)
}

struct Workspace {
    gram: Vec<f64>,
    normal: Vec<f64>,
    beta: Vec<f64>,
}
struct Data {
    mask: Vec<bool>,
    n: usize,
    df: f64,
    counts: Vec<f64>,
    // Columns y, X, optional WX, optional temporal lag. Their spatial lags follow separately.
    k: usize,
    within: Vec<[f64; 3]>,
    between: Vec<(f64, Vec<[f64; 3]>)>,
    tr: Vec<f64>,
    condition_number: f64,
    cols: Vec<Vec<f64>>,
    lags: Vec<Vec<f64>>,
}
impl Panel<'_> {
    fn prepare(&self, spec: Spec) -> Result<Data> {
        let n = self.w.size();
        let len = self.y.len();
        let p = self.p;
        if p == 0 || len == 0 || !len.is_multiple_of(n) || len.checked_mul(p) != Some(self.x.len())
        {
            return Err("invalid panel shape");
        }
        let t = len / n;
        let start = spec.dynamic as usize;
        if t <= start {
            return Err("missing initial period");
        }
        let mut cols = vec![vec![0.; len]; 1 + p + start];
        let mut lags = vec![
            vec![0.; len];
            match spec.model {
                Model::Lag => 1,
                Model::Durbin => 1 + p,
                Model::Error => cols.len(),
            }
        ];
        let mut counts = vec![0.; n];
        let mut mask = vec![false; len];
        for i in 0..len {
            let xs = &self.x[i * p..i * p + p];
            if self.y[i].is_infinite() || xs.iter().any(|v| v.is_infinite()) {
                return Err("infinite observation");
            }
            if self.y[i].is_nan() || xs.iter().any(|v| v.is_nan()) {
                continue;
            }
            if spec.dynamic && (i < n || self.y[i - n].is_nan()) {
                continue;
            }
            mask[i] = true;
            counts[i % n] += 1.;
            cols[0][i] = self.y[i];
            for j in 0..p {
                cols[j + 1][i] = self.x[i * p + j]
            }
            if spec.dynamic {
                cols[p + 1][i] = self.y[i - n]
            }
        }
        let fe = spec.effects == Effects::Fixed;
        if counts.iter().any(|&c| c < if fe { 2. } else { 1. }) {
            return Err("insufficient periods per unit");
        }
        let df = counts.iter().sum::<f64>() - if fe { n as f64 } else { 0. };
        let mut tr = vec![0.; ORDER + 1];
        let mut groups = std::collections::BTreeMap::new();
        for (k, active) in mask.chunks(n).enumerate().skip(start) {
            let range = k * n..(k + 1) * n;
            for (a, b) in cols.iter().zip(&mut lags) {
                self.w.lag(&a[range.clone()], &mut b[range.clone()]);
                for (v, &on) in b[range.clone()].iter_mut().zip(active) {
                    if !on {
                        *v = 0.
                    }
                }
            }
            *groups.entry(active).or_insert(0usize) += 1;
        }
        for (active, freq) in groups {
            let wt: Vec<_> = counts
                .iter()
                .zip(active)
                .map(|(&c, &on)| {
                    if !on {
                        0.
                    } else if fe {
                        1. - 1. / c
                    } else {
                        1.
                    }
                })
                .collect();
            let graph;
            let w = if active.iter().all(|x| *x) {
                self.w
            } else {
                graph = self.w.mask(active);
                &graph
            };
            for (v, m) in tr.iter_mut().zip(traces(w, &wt)) {
                *v += freq as f64 * m
            }
        }
        if spec.model == Model::Durbin {
            cols.splice(1 + p..1 + p, lags.drain(1..));
        }
        if df <= cols.len() as f64 {
            return Err("insufficient degrees of freedom");
        }
        // Accumulate centered cross-products as polynomials in the spatial parameter.
        let k = cols.len();
        let mut design = nalgebra::DMatrix::zeros(len, k - 1);
        let mut within = vec![[0.; 3]; k * k];
        let mut between = std::collections::BTreeMap::new();
        let mut means = vec![[0.; 2]; k];
        let mut row = means.clone();
        for (i, &c) in counts.iter().enumerate() {
            means.fill([0.; 2]);
            for a in (i..len).step_by(n).filter(|&a| mask[a]) {
                for j in 0..k {
                    means[j][0] += cols[j][a] / c;
                    if j == 0 || spec.model == Model::Error {
                        means[j][1] -= lags[j][a] / c
                    }
                }
            }
            if !fe {
                let mat = between
                    .entry(c as usize)
                    .or_insert_with(|| vec![[0.; 3]; k * k]);
                accumulate(mat, &means, c)
            }
            for a in (i..len).step_by(n).filter(|&a| mask[a]) {
                for j in 0..k {
                    let lag = if j == 0 || spec.model == Model::Error {
                        -lags[j][a]
                    } else {
                        0.
                    };
                    row[j] = [cols[j][a] - means[j][0], lag - means[j][1]];
                    if j > 0 {
                        design[(a, j - 1)] = if fe { row[j][0] } else { cols[j][a] };
                    }
                }
                accumulate(&mut within, &row, 1.);
            }
        }
        if fe {
            for (j, col) in cols.iter().enumerate().skip(1) {
                if design.column(j - 1).norm() <= 1e-12 * dot(col, col).sqrt() {
                    return Err("time-invariant predictor in FE design");
                }
            }
        }
        let condition_number = scaled_condition(design)?;
        Ok(Data {
            condition_number,
            cols,
            lags,
            mask,
            n,
            df,
            counts,
            k,
            within,
            between: between.into_iter().map(|(c, m)| (c as f64, m)).collect(),
            tr,
        })
    }
    pub fn fit(&self, spec: Spec) -> Result<Fit> {
        self.estimate(spec, &self.prepare(spec)?)
    }
    fn estimate(&self, spec: Spec, data: &Data) -> Result<Fit> {
        let balanced = data
            .counts
            .iter()
            .all(|&c| c as usize == self.y.len() / data.n - spec.dynamic as usize);
        let re = spec.effects == Effects::Random;
        let p = data.k - 1;
        let workspace = std::cell::RefCell::new(Workspace {
            gram: vec![0.; data.k * data.k],
            normal: vec![0.; p * p],
            beta: vec![0.; p],
        });
        let profile = |rho, ratio| data.profile(rho, ratio, &mut workspace.borrow_mut());
        let evaluate = |rho, ratio| profile(rho, ratio).map_or(f64::INFINITY, |x| x.0);
        let ratio_at = |rho| {
            if !re {
                return 0.;
            }
            let x = minimize(0., 18., |u| evaluate(rho, u.exp_m1())).exp_m1();
            if evaluate(rho, 0.) <= evaluate(rho, x) {
                0.
            } else {
                x
            }
        };
        let rho = if !re && spec.model != Model::Error {
            let a = profile(0., 0.)?.1;
            let plus = profile(1., 0.)?.1;
            let minus = profile(-1., 0.)?.1;
            lag_root(
                a,
                (minus - plus) * 0.25,
                (minus + plus) * 0.5 - a,
                &data.tr,
                data.df,
            )?
        } else {
            minimize(-0.9, 0.9, |r| evaluate(r, ratio_at(r)))
        };
        let ratio = ratio_at(rho);
        let (objective, sigma2) = profile(rho, ratio)?;
        let mut raw = workspace.into_inner().beta;
        if rho.abs() > 0.89999 || ratio > 18f64.exp_m1() * 0.99999 {
            return Err("optimum on search boundary");
        }
        raw.push(rho);
        let k = raw.len();
        let dim = k + usize::from(ratio > 0.);
        let l = chol(data.information(&raw, ratio, sigma2), dim)?;
        let mut covariance = vec![];
        for j in 0..k {
            let mut e = vec![0.; dim];
            e[j] = 1.;
            covariance.extend_from_slice(&solve(&l, e)[..k])
        }
        let mut coef = raw.clone();
        if spec.dynamic && !re {
            let g = raw[k - 2];
            let mut score = vec![0.; k];
            if g.abs() >= 1. {
                return Err("unstable temporal lag");
            }
            if !balanced {
                let (dg, dr) = gap_score(self.w, data, g, rho, spec.model == Model::Error);
                score[k - 2] = dg;
                score[k - 1] = dr;
            } else if spec.model == Model::Error {
                score[k - 2] = data.n as f64 / (1. - g)
            } else {
                let r = rho / (1. - g);
                if rho.abs() + g.abs() >= 1. || r.abs() > 0.9 {
                    return Err("dynamic feedback outside trace domain");
                }
                let scale = data.n as f64 / data.df;
                score[k - 2] = scale * series(&data.tr, r) / (1. - g);
                score[k - 1] =
                    scale * (series(&data.tr[1..], r) / (1. - g) - series(&data.tr[1..], rho));
            }
            for (v, row) in coef.iter_mut().zip(covariance.chunks(k)) {
                *v += dot(row, &score)
            }
        }
        if !stable(spec, &coef) || !stable(spec, &raw) {
            return Err("unstable estimate");
        }
        Ok(Fit {
            spec,
            p: self.p,
            observations: data.counts.iter().sum::<f64>() as usize,
            balanced,
            raw,
            coef,
            covariance,
            sigma2,
            variance_ratio: ratio,
            condition_number: data.condition_number,
            log_likelihood: -objective - 0.5 * data.df * (1. + std::f64::consts::TAU.ln()),
        })
    }
}
fn stable(spec: Spec, v: &[f64]) -> bool {
    let r = v[v.len() - 1].abs();
    let g = if spec.dynamic {
        v[v.len() - 2].abs()
    } else {
        0.
    };
    r < 1. && g < 1. && (spec.model == Model::Error || g + r < 1.)
}
fn accumulate(mat: &mut [[f64; 3]], row: &[[f64; 2]], weight: f64) {
    for (j, &[x, y]) in row.iter().enumerate() {
        for (h, &[a, b]) in row[..=j].iter().enumerate() {
            let v = &mut mat[j * row.len() + h];
            v[0] += weight * x * a;
            v[1] += weight * (x * b + y * a);
            v[2] += weight * y * b;
        }
    }
}
impl Data {
    // Differentiate RSS/2 = v' G(rho,log(1+q)) v / 2 with v=(1,-beta).
    // The last step profiles out the innovation variance.
    fn information(&self, raw: &[f64], q: f64, sigma2: f64) -> Vec<f64> {
        let k = self.k;
        let dim = k + usize::from(q > 0.);
        let r = raw[k - 1];
        let mut h = vec![0.; dim * dim];
        let mut g = vec![0.; dim];
        let v = |i: usize| if i == 0 { 1. } else { -raw[i - 1] };
        let mut add = |matrix: &[[f64; 3]], count: f64| {
            let w = (1. + count * q).recip();
            let u = count * (1. + q) * w;
            for i in 0..k {
                for j in 0..k {
                    let [a, b, c] = matrix[i.max(j) * k + i.min(j)];
                    let value = w * (a + r * (b + r * c));
                    let dr = w * (b + 2. * r * c);
                    let pair = 0.5 * v(i) * v(j);
                    g[k - 1] += pair * dr;
                    h[(k - 1) * dim + k - 1] += 2. * pair * w * c;
                    if q > 0. {
                        g[k] -= pair * u * value;
                        h[k * dim + k - 1] -= pair * u * dr;
                        h[k * dim + k] += pair * u * (2. * u - 1.) * value;
                    }
                    if i > 0 {
                        g[i - 1] -= value * v(j);
                        h[(k - 1) * dim + i - 1] -= dr * v(j);
                        if q > 0. {
                            h[k * dim + i - 1] += u * value * v(j);
                        }
                        if j > 0 {
                            h[(i - 1) * dim + j - 1] += value;
                        }
                    }
                }
            }
        };
        add(&self.within, 0.);
        for (c, m) in &self.between {
            add(m, *c);
        }
        for i in 0..dim {
            for j in 0..=i {
                let cell = &mut h[i * dim + j];
                *cell = (*cell - 2. * g[i] * g[j] / (sigma2 * self.df)) / sigma2;
            }
        }
        h[(k - 1) * dim + k - 1] += (2..self.tr.len())
            .rev()
            .fold(0., |s, j| s * r + (j - 1) as f64 * self.tr[j]);
        if q > 0. {
            for c in &self.counts {
                let u = c * (1. + q) / (1. + c * q);
                h[k * dim + k] += 0.5 * u * (1. - u);
            }
        }
        h
    }

    fn profile(&self, r: f64, q: f64, work: &mut Workspace) -> Result<(f64, f64)> {
        let k = self.k;
        let eval = |v: &[f64; 3]| v[0] + r * (v[1] + r * v[2]);
        let Workspace {
            gram,
            normal: a,
            beta: b,
        } = work;
        for (v, m) in gram.iter_mut().zip(&self.within) {
            *v = eval(m);
        }
        for (c, m) in &self.between {
            for (v, z) in gram.iter_mut().zip(m) {
                *v += eval(z) / (1. + q * c)
            }
        }
        let det = if q == 0. {
            0.
        } else {
            self.counts.iter().map(|c| (q * c).ln_1p()).sum()
        };
        let p = k - 1;

        for j in 1..k {
            b[j - 1] = gram[j * k];
            for h in 1..=j {
                a[(j - 1) * p + h - 1] = gram[j * k + h]
            }
        }
        factor(a, p)?;
        substitute(a, b);
        let mut rss = gram[0];
        for j in 1..k {
            rss += b[j - 1]
                * (gram[j * k + j] * b[j - 1]
                    + 2. * (dot(&gram[j * k + 1..j * k + j], &b[..j - 1]) - gram[j * k]));
        }
        let var = rss / self.df;
        if !var.is_finite() || var <= 0. || rss <= gram[0] * 1e-13 {
            return Err("invalid residual variance");
        }
        Ok((0.5 * (self.df * var.ln() + det) - logdet(&self.tr, r), var))
    }
}
#[derive(Debug)]
pub struct Impacts {
    /// Entries in direct, indirect, total order.
    pub estimate: [f64; 3],
    pub sd: [f64; 3],
    pub rejected: usize,
}
impl Weights {
    /// Reuses power moments across coefficient draws. Dispersion is conditional on trace probes.
    pub fn impacts(
        &self,
        fit: &Fit,
        j: usize,
        long_run: bool,
        draws: usize,
        seed: u64,
    ) -> Result<Impacts> {
        let k = fit.coef.len();
        if j >= fit.p
            || draws < 2
            || k != fit.p * (1 + (fit.spec.model == Model::Durbin) as usize)
                + 1
                + fit.spec.dynamic as usize
            || fit.covariance.len() != k * k
        {
            return Err("invalid impacts request");
        }
        let n = self.size();
        let (tr, total) = self.moments.get_or_init(|| {
            let ones = vec![1.; n];
            let tr = traces(self, &ones);
            let mut a = ones.clone();
            let mut b = a.clone();
            let mut total = vec![0.; ORDER + 1];
            for s in &mut total {
                *s = a.iter().sum();
                self.lag(&a, &mut b);
                std::mem::swap(&mut a, &mut b)
            }
            (tr, total)
        });
        let calc = |v: &[f64]| {
            let scale = if long_run && fit.spec.dynamic {
                1. - v[k - 2]
            } else {
                1.
            };
            let r = if fit.spec.model == Model::Error {
                0.
            } else {
                v[k - 1] / scale
            };
            if !stable(fit.spec, v) || r.abs() > 0.9 {
                return None;
            }
            let theta = if fit.spec.model == Model::Durbin {
                v[fit.p + j]
            } else {
                0.
            };
            let apply =
                |m: &[f64]| (v[j] * series(m, r) + theta * series(&m[1..], r)) / (scale * n as f64);
            let d = apply(tr);
            let t = apply(total);
            Some([d, t - d, t])
        };
        let estimate = calc(&fit.coef).ok_or("impact outside trace domain")?;
        let l = chol(fit.covariance.clone(), k)?;
        let mut rng = Rng(seed);
        let mut v = vec![0.; k];
        let mut z = v.clone();
        let mut rejected = 0;
        let mut mean = [0.; 3];
        let mut sd = mean;
        let mut count = 0;
        while count < draws {
            for i in 0..k {
                z[i] = rng.normal();
                v[i] = fit.coef[i] + dot(&l[i * k..=i * k + i], &z[..=i])
            }
            if let Some(x) = calc(&v) {
                count += 1;
                for i in 0..3 {
                    let delta = x[i] - mean[i];
                    mean[i] += delta / count as f64;
                    sd[i] += delta * (x[i] - mean[i])
                }
            } else {
                rejected += 1;
                if rejected > draws.saturating_mul(20) {
                    return Err("insufficient admissible draws");
                }
            }
        }
        for s in &mut sd {
            *s = (*s / (draws - 1) as f64).sqrt()
        }
        Ok(Impacts {
            estimate,
            sd,
            rejected,
        })
    }
}

// Propagate the response to the same spatial probe at each observed date.
// Past shocks contribute through the unit mean. A gap resets the unit's history.
fn gap_score(w: &Weights, data: &Data, g: f64, r: f64, error: bool) -> (f64, f64) {
    let n = w.size();
    let exact = n <= 128;
    let runs = if exact { n } else { 64 };
    let mut rng = Rng(845);
    let mut z = vec![0.; n];
    let mut state = z.clone();
    let mut tmp = z.clone();
    let mut input = z.clone();
    let mut previous = z.clone();
    let (mut dg, mut dr) = (0., 0.);
    for probe in 0..runs {
        if exact {
            z.fill(0.);
            z[probe] = 1.
        } else {
            for x in &mut z {
                *x = if rng.uniform() < 0.5 { -1. } else { 1. }
            }
        }
        state.fill(0.);
        for on in data.mask.chunks_exact(n).skip(1) {
            for i in 0..n {
                previous[i] = if on[i] { state[i] } else { 0. };
                input[i] = if on[i] { z[i] } else { 0. };
            }
            if error {
                w.lag(&previous, &mut tmp);
                for i in 0..n {
                    dg += input[i] * (previous[i] - r * tmp[i]) / data.counts[i]
                }
            } else {
                for i in 0..n {
                    dg += input[i] * previous[i] / data.counts[i];
                    input[i] += g * previous[i]
                }
            }
            let invert = |rhs: &[f64], solution: &mut [f64], work: &mut [f64]| {
                solution.copy_from_slice(rhs);
                for _ in 0..ORDER {
                    w.lag(solution, work);
                    let mut delta: f64 = 0.;
                    for i in 0..n {
                        let next = if on[i] { rhs[i] + r * work[i] } else { 0. };
                        delta = delta.max((solution[i] - next).abs());
                        solution[i] = next;
                    }
                    if delta < 1e-13 {
                        break;
                    }
                }
            };
            invert(&input, &mut state, &mut tmp);
            if error {
                for i in 0..n {
                    state[i] += g * previous[i]
                }
            } else {
                // Remove the contemporaneous response already included in the Jacobian.
                invert(&previous, &mut input, &mut tmp);
                w.lag(&input, &mut tmp);
                for i in 0..n {
                    if on[i] {
                        dr += z[i] * g * tmp[i] / data.counts[i]
                    }
                }
            }
        }
    }
    let scale = if exact { 1. } else { 1. / runs as f64 };
    (dg * scale, dr * scale)
}

// The profiled RSS of a fixed-design FE lag model is a - 2 b rho + c rho².
pub(super) fn lag_root(a: f64, b: f64, c: f64, tr: &[f64], df: f64) -> Result<f64> {
    let (mut lo, mut hi) = (-0.9, 0.9);
    for _ in 0..48 {
        let r = (lo + hi) * 0.5;
        let rss = a - r * (2. * b - r * c);
        // Evaluate four interleaved polynomials to break the Horner dependency chain.
        let mut h = [0_f64; 4];

        let r4 = (r * r) * (r * r);
        for block in tr[1..].as_chunks::<4>().0.iter().rev() {
            for j in 0..4 {
                h[j] = h[j].mul_add(r4, block[j]);
            }
        }
        if df * (b - r * c) > rss * series(&h, r) {
            lo = r;
        } else {
            hi = r;
        }
    }
    let r = (lo + hi) * 0.5;
    if r.abs() > 0.89999 {
        return Err("optimum on search boundary");
    }
    Ok(r)
}
