use super::*;
use std::{cmp::Ordering, collections::BinaryHeap};
#[derive(Clone, Copy, Debug)]
struct Neighbor(f64, usize);
impl PartialEq for Neighbor {
    fn eq(&self, b: &Self) -> bool {
        self.cmp(b) == Ordering::Equal
    }
}
impl Eq for Neighbor {}
impl PartialOrd for Neighbor {
    fn partial_cmp(&self, b: &Self) -> Option<Ordering> {
        Some(self.cmp(b))
    }
}
impl Ord for Neighbor {
    fn cmp(&self, b: &Self) -> Ordering {
        self.0.total_cmp(&b.0).then(self.1.cmp(&b.1))
    }
}

fn build(ids: &mut [usize], xy: &[[f64; 2]], axis: usize) {
    if ids.is_empty() {
        return;
    }
    let (left, _, right) = ids.select_nth_unstable_by(ids.len() / 2, |&i, &j| {
        xy[i][axis].total_cmp(&xy[j][axis]).then(i.cmp(&j))
    });
    build(left, xy, 1 - axis);
    build(right, xy, 1 - axis)
}
fn nearest(
    ids: &[usize],
    xy: &[[f64; 2]],
    i: usize,
    axis: usize,
    k: usize,
    h: &mut BinaryHeap<Neighbor>,
) {
    if ids.is_empty() {
        return;
    }
    let mid = ids.len() / 2;
    let j = ids[mid];
    let a = xy[i][axis] - xy[j][axis];
    let b = xy[i][1 - axis] - xy[j][1 - axis];
    let v = Neighbor(a * a + b * b, j);
    if i != j {
        if h.len() < k {
            h.push(v)
        } else if v < *h.peek().unwrap() {
            *h.peek_mut().unwrap() = v
        }
    }
    let (mut near, mut far) = (&ids[..mid], &ids[mid + 1..]);
    if a > 0. {
        std::mem::swap(&mut near, &mut far)
    }
    nearest(near, xy, i, 1 - axis, k, h);
    if h.len() < k || a * a <= h.peek().unwrap().0 {
        nearest(far, xy, i, 1 - axis, k, h)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LocalOptions {
    pub min_neighbors: usize,
    pub max_neighbors: usize,
    pub quantile: Option<f64>,
    pub tolerance: f64,
    pub max_sweeps: usize,
}
#[derive(Debug)]
pub struct Surface {
    pub coefficients: Vec<f64>,
    pub bandwidths: Vec<usize>,
    pub cv_loss: Vec<f64>,
    pub residuals: Vec<f64>,
    pub sweeps: usize,
    pub converged: bool,
}
struct Smoother<'a> {
    x: &'a [f64],
    partial: &'a [f64],
    p: usize,
    j: usize,
    neighbors: &'a [Neighbor],
    width: usize,
    tau: Option<f64>,
    scratch: Vec<(f64, f64)>,
}
impl Smoother<'_> {
    fn fit(&mut self, i: usize, k: usize, include: bool) -> Option<f64> {
        let row = &self.neighbors[i * self.width..i * self.width + k];
        let radius = row[k - 1].0 * (1. + 1e-7);
        let mut num = 0.;
        let mut den = 0.;
        self.scratch.clear();
        for &Neighbor(d, id) in row.iter().chain(include.then_some(&Neighbor(0., i))) {
            let w = if radius == 0. {
                1.
            } else {
                (1. - d / radius).powi(2)
            };
            let x = self.x[id * self.p + self.j];
            let y = self.partial[id];
            if x == 0. {
                continue;
            }
            if let Some(q) = self.tau {
                let weight = w * x.abs();
                self.scratch.push((y / x, weight));
                num += weight * if x > 0. { q } else { 1. - q };
                den += weight;
            } else {
                num += w * x * y;
                den += w * x * x
            }
        }
        if den <= 0. {
            return None;
        }
        if self.tau.is_none() {
            return Some(num / den);
        }
        // Weighted order statistic of signed-regressor breakpoints.
        let mut s = self.scratch.as_mut_slice();
        loop {
            let (left, mid, right) =
                s.select_nth_unstable_by(s.len() / 2, |a, b| a.0.total_cmp(&b.0));
            let mass = left.iter().map(|p| p.1).sum::<f64>();
            if num <= mass && !left.is_empty() {
                s = left
            } else if num <= mass + mid.1 || right.is_empty() {
                return Some(mid.0);
            } else {
                num -= mass + mid.1;
                s = right
            }
        }
    }
    fn loss(&mut self, k: usize) -> f64 {
        let mut sum = 0.;
        for i in 0..self.partial.len() {
            let Some(b) = self.fit(i, k, false) else {
                return f64::INFINITY;
            };
            let r = self.partial[i] - b * self.x[i * self.p + self.j];
            sum += if let Some(t) = self.tau {
                r * (if r < 0. { t - 1. } else { t })
            } else {
                r * r
            };
        }
        sum
    }
    fn bandwidth(&mut self, mut a: usize, mut b: usize) -> Result<(usize, f64)> {
        let mut cache = vec![None; b + 1];
        let mut score = |k: usize| *cache[k].get_or_insert_with(|| self.loss(k));
        let exhaustive = b - a <= 32;
        while !exhaustive && b - a > 6 {
            let gap = ((b - a) as f64 * (3. - 5f64.sqrt()) / 2.).round() as usize;
            let (c, d) = (a + gap, b - gap);
            if score(c) < score(d) {
                b = d
            } else {
                a = c
            }
        }
        let k = (a..=b)
            .min_by(|&i, &j| score(i).total_cmp(&score(j)))
            .unwrap();
        if !score(k).is_finite() {
            return Err("unidentified local coefficient");
        }
        Ok((k, score(k)))
    }
}
/// Planar coordinates. Include a column of ones if an intercept is desired.
pub fn mgwr(xy: &[[f64; 2]], x: &[f64], y: &[f64], opt: LocalOptions) -> Result<Surface> {
    let n = y.len();
    let width = opt.max_neighbors;
    if n != xy.len()
        || width >= n
        || opt.min_neighbors < 2
        || opt.min_neighbors > width
        || opt.max_sweeps == 0
        || !opt.tolerance.is_finite()
        || opt.tolerance <= 0.
        || opt.quantile.is_some_and(|q| !(q > 0. && q < 1.))
        || x.is_empty()
        || !x.len().is_multiple_of(n)
        || !xy.iter().flatten().chain(x).chain(y).all(|v| v.is_finite())
    {
        return Err("invalid local inputs");
    }
    let p = x.len() / n;
    rank_check(n, p, |i, j| x[i * p + j])?;
    let mut ids: Vec<_> = (0..n).collect();
    build(&mut ids, xy, 0);
    let mut neighbors =
        vec![Neighbor(0., 0); n.checked_mul(width).ok_or("neighbor count overflow")?];
    let workers = if n >= 4096 {
        std::thread::available_parallelism().map_or(1, |v| v.get().min(8))
    } else {
        1
    };
    let chunk = n.div_ceil(workers);
    let query = |start: usize, block: &mut [Neighbor]| {
        let mut heap = BinaryHeap::with_capacity(width);
        for (j, row) in block.chunks_exact_mut(width).enumerate() {
            nearest(&ids, xy, start + j, 0, width, &mut heap);
            row.copy_from_slice(heap.as_slice());
            heap.clear();
            row.sort_unstable();
        }
    };
    if workers == 1 {
        query(0, &mut neighbors);
    } else {
        std::thread::scope(|scope| {
            for (i, block) in neighbors.chunks_mut(chunk * width).enumerate() {
                scope.spawn(move || query(i * chunk, block));
            }
        });
    }
    if neighbors.iter().any(|r| !(r.0 * 1.0000001).is_finite()) {
        return Err("distance overflow");
    }
    let mut fit = Surface {
        coefficients: vec![0.; x.len()],
        bandwidths: vec![0; p],
        cv_loss: vec![0.; p],
        residuals: y.to_vec(),
        sweeps: 0,
        converged: false,
    };
    let mut partial = vec![0.; n];
    let mut scratch = Vec::with_capacity(width + 1);
    for sweep in 1..=opt.max_sweeps {
        let mut change = 0.;
        let mut norm = 0.;
        let mut same = true;
        for j in 0..p {
            for i in 0..n {
                partial[i] = fit.residuals[i] + x[i * p + j] * fit.coefficients[i * p + j]
            }
            let mut s = Smoother {
                x,
                partial: &partial,
                p,
                j,
                neighbors: &neighbors,
                width,
                tau: opt.quantile,
                scratch,
            };
            let (k, loss) = s.bandwidth(opt.min_neighbors, width)?;
            fit.cv_loss[j] = loss;
            same &= fit.bandwidths[j] == k;
            fit.bandwidths[j] = k;
            for i in 0..n {
                let b = s.fit(i, k, true).ok_or("singular local fit")?;
                let v = x[i * p + j] * b;
                norm += v * v;
                let r = partial[i] - v;
                change += (r - fit.residuals[i]).powi(2);
                fit.coefficients[i * p + j] = b;
                fit.residuals[i] = r;
            }
            scratch = s.scratch;
        }
        fit.sweeps = sweep;
        if !change.is_finite() || !norm.is_finite() {
            return Err("nonfinite backfit");
        }
        if same && change <= opt.tolerance.powi(2) * norm {
            fit.converged = true;
            break;
        }
    }
    Ok(fit)
}
