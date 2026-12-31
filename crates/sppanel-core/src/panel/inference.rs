use super::*;
use nalgebra::{DMatrix, DVector};

#[derive(Clone, Copy, Debug)]
pub enum Inference {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1,
    Crv2,
    Crv3,
    Hac(usize),
    Wild { draws: usize, seed: u64 },
    JointHac(usize),
}

#[derive(Debug)]
pub struct Robust {
    pub joint: bool,
    pub covariance: Vec<f64>,
    pub standard_errors: Vec<f64>,
}

fn bartlett(scores: &DMatrix<f64>, lags: usize) -> Result<DMatrix<f64>> {
    let t = scores.ncols();
    if lags >= t {
        return Err("HAC lag exceeds sample");
    }
    let mut meat = scores * scores.transpose();
    for j in 1..=lags {
        let cross = scores.columns(j, t - j) * scores.columns(0, t - j).transpose();
        meat += (cross.transpose() + cross) * (1. - j as f64 / (lags + 1) as f64);
    }
    Ok(meat)
}

impl Panel<'_> {
    /// Conditional slope covariance, or joint profile-score HAC for balanced FE.
    /// All scores are evaluated before the dynamic point correction.
    pub fn fit_robust(&self, spec: Spec, method: Inference) -> Result<(Fit, Robust)> {
        let data = self.prepare(spec)?;
        let fit = self.estimate(spec, &data)?;
        let k = data.k - 1;
        let n = data.n;
        let t = data.mask.len() / n;
        let fe = spec.effects == Effects::Fixed;
        let rho = fit.raw[k];
        let mut z = DMatrix::<f64>::zeros(self.y.len(), k + 1);
        let mut dz = DMatrix::<f64>::zeros(self.y.len(), k + 1);
        for (i, &count) in data.counts.iter().enumerate() {
            let theta = if fe {
                1.
            } else {
                1. - (1. + count * fit.variance_ratio).sqrt().recip()
            };
            for j in 0..=k {
                let mut mean = 0.;
                let mut dmean = 0.;
                for a in (i..self.y.len()).step_by(n).filter(|&a| data.mask[a]) {
                    let d = if j == 0 || spec.model == Model::Error {
                        -data.lags[j][a]
                    } else {
                        0.
                    };
                    z[(a, j)] = data.cols[j][a] + rho * d;
                    dz[(a, j)] = d;
                    mean += z[(a, j)] / count;
                    dmean += d / count;
                }
                for a in (i..self.y.len()).step_by(n).filter(|&a| data.mask[a]) {
                    z[(a, j)] -= theta * mean;
                    dz[(a, j)] -= theta * dmean;
                }
            }
        }
        let x = z.columns(1, k);
        let beta = DVector::from_column_slice(&fit.raw[..k]);
        let e = z.column(0) - x * &beta;
        let joint = matches!(method, Inference::JointHac(_));
        let cov = if let Inference::JointHac(lags) = method {
            if !fe || !fit.balanced {
                return Err("joint HAC requires balanced FE");
            }
            let de = dz.column(0) - dz.columns(1, k) * beta;
            let mut scores = DMatrix::<f64>::zeros(k + 1, t);
            let mut rss = DVector::<f64>::zeros(t);
            for (i, &v) in e.iter().enumerate() {
                for j in 0..k {
                    scores[(j, i / n)] += x[(i, j)] * v;
                }
                scores[(k, i / n)] -= de[i] * v;
                rss[i / n] += v * v;
            }
            // Project the variance nuisance score out of the date scores.
            let adjustment = scores.column_sum() / rss.sum();
            scores = (scores - adjustment * rss.transpose()) / fit.sigma2;
            let bread = DMatrix::from_row_slice(k + 1, k + 1, &fit.covariance);
            let start = spec.dynamic as usize;
            &bread
                * bartlett(&scores.columns(start, t - start).into_owned(), lags)?
                * bread.transpose()
        } else {
            let svd = x
                .into_owned()
                .try_svd(true, true, 1e-14, 1000)
                .ok_or("SVD failed")?;
            if svd.singular_values.min() <= svd.singular_values.max() * 1e-12 {
                return Err("singular transformed design");
            }
            let u = svd.u.unwrap();
            let transform = svd.v_t.unwrap().transpose()
                * DMatrix::from_diagonal(&svd.singular_values.map(f64::recip));
            let mut units = DMatrix::<f64>::zeros(k, n);
            let mut dates = DMatrix::<f64>::zeros(k, t);
            let mut meat = DMatrix::<f64>::zeros(k, k);
            let mut score = DVector::<f64>::zeros(k);
            for (i, &v) in e.iter().enumerate() {
                if !data.mask[i] {
                    continue;
                }
                for j in 0..k {
                    score[j] = u[(i, j)] * v;
                    units[(j, i % n)] += score[j];
                    dates[(j, i / n)] += score[j];
                }
                if matches!(
                    method,
                    Inference::Hc0 | Inference::Hc1 | Inference::Hc2 | Inference::Hc3
                ) {
                    let scale = if matches!(method, Inference::Hc2 | Inference::Hc3) {
                        let d = 1.
                            - u.row(i).norm_squared()
                            - if fe { 1. / data.counts[i % n] } else { 0. };
                        if d <= 1e-12 {
                            return Err("unit leverage");
                        }
                        if matches!(method, Inference::Hc2) {
                            1. / d
                        } else {
                            1. / (d * d)
                        }
                    } else {
                        1.
                    };
                    meat.ger(scale, &score, &score, 1.);
                }
            }
            let m = fit.observations as f64;
            let df = data.df - k as f64;
            if n < 2 {
                return Err("at least two clusters required");
            }
            match method {
                Inference::Hc1 => meat *= m / df,
                Inference::Crv1 => {
                    meat = &units * units.transpose() * (n as f64 / (n - 1) as f64 * (m - 1.) / df)
                }
                Inference::Crv2 | Inference::Crv3 => {
                    // U_g' (I - U_g U_g')^-d = (I - U_g' U_g)^-d U_g'.
                    for i in 0..n {
                        let group = DMatrix::from_fn(t, k, |a, b| u[(a * n + i, b)]);
                        let eig =
                            (DMatrix::identity(k, k) - group.transpose() * group).symmetric_eigen();
                        if eig.eigenvalues.min() <= 1e-12 {
                            return Err("singular cluster leverage");
                        }
                        let mut v = eig.eigenvectors.transpose() * units.column(i);
                        for (s, &d) in v.iter_mut().zip(eig.eigenvalues.iter()) {
                            *s /= if matches!(method, Inference::Crv2) {
                                d.sqrt()
                            } else {
                                d
                            };
                        }
                        let adj = eig.eigenvectors * v;
                        meat.ger(1., &adj, &adj, 1.);
                    }
                    if matches!(method, Inference::Crv3) {
                        meat *= (n - 1) as f64 / n as f64;
                    }
                }
                Inference::Hac(lags) => meat = bartlett(&dates, lags)?,
                Inference::Wild { draws, seed } => {
                    if draws < 2 {
                        return Err("at least two wild draws required");
                    }
                    let mut rng = Rng(seed);
                    let mut signs = DVector::<f64>::zeros(n);
                    let mut avg = DVector::<f64>::zeros(k);
                    for d in 1..=draws {
                        for s in signs.iter_mut() {
                            *s = if rng.uniform() < 0.5 { -1. } else { 1. };
                        }
                        score.gemv(1., &units, &signs, 0.);
                        score -= &avg;
                        avg.axpy(1. / d as f64, &score, 1.);
                        meat.ger((d - 1) as f64 / d as f64, &score, &score, 1.);
                    }
                    meat /= (draws - 1) as f64;
                }
                _ => {}
            }
            &transform * meat * transform.transpose()
        };
        if !cov.iter().all(|v| v.is_finite()) || cov.diagonal().min() < 0. {
            return Err("invalid robust covariance");
        }
        Ok((
            fit,
            Robust {
                joint,
                covariance: cov.transpose().as_slice().to_vec(),
                standard_errors: cov.diagonal().iter().map(|v| v.sqrt()).collect(),
            },
        ))
    }
}
