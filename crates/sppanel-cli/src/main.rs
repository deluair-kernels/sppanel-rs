use sppanel_core::*;
use std::{env, fs};
const HELP:&str="sppanel panel lag|durbin|error fe|re static|dynamic N edges.csv panel.csv [draws]\nsppanel local min max mean|quantile points.csv";
type Output<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn read(path: &str) -> Output<(usize, Vec<f64>)> {
    let mut width = 0;
    let mut data = vec![];
    for line in fs::read_to_string(path)?.lines() {
        let start = data.len();
        for cell in line.split(',') {
            data.push(cell.trim().parse::<f64>()?)
        }
        if width == 0 {
            width = data.len()
        }
        if data.len() - start != width {
            return Err("ragged CSV".into());
        }
    }
    Ok((width, data))
}
fn index(v: f64, n: usize) -> Output<usize> {
    if v >= 0. && v < n as f64 && v.fract() == 0. {
        Ok(v as usize)
    } else {
        Err("invalid unit index".into())
    }
}
fn main() -> Output<()> {
    let a: Vec<_> = env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("panel") if (8..=9).contains(&a.len()) => {
            let model = match a[2].as_str() {
                "lag" => Model::Lag,
                "durbin" => Model::Durbin,
                "error" => Model::Error,
                _ => return Err(HELP.into()),
            };
            let effects = match a[3].as_str() {
                "fe" => Effects::Fixed,
                "re" => Effects::Random,
                _ => return Err(HELP.into()),
            };
            let dynamic = match a[4].as_str() {
                "static" => false,
                "dynamic" => true,
                _ => return Err(HELP.into()),
            };
            let n = a[5].parse()?;
            let mut rows = vec![vec![]; n];
            let (width, edges) = read(&a[6])?;
            if width != 3 {
                return Err("expected i,j,weight".into());
            }
            for e in edges.chunks(3) {
                rows[index(e[0], n)?].push((index(e[1], n)?, e[2]))
            }
            let w = Weights::new(rows)?;
            let (width, data) = read(&a[7])?;
            if width < 2 {
                return Err("expected y,x...".into());
            }
            let mut x = vec![];
            let mut y = vec![];
            for r in data.chunks(width) {
                y.push(r[0]);
                x.extend_from_slice(&r[1..])
            }
            let fit = Panel {
                w: &w,
                y: &y,
                x: &x,
                p: width - 1,
            }
            .fit(Spec {
                model,
                effects,
                dynamic,
            })?;
            let mut impacts = vec![];
            if let Some(count) = a.get(8) {
                for j in 0..fit.p {
                    for long in [false, true] {
                        if long && !dynamic {
                            continue;
                        }
                        let imp = w.impacts(&fit, j, long, count.parse()?, 42)?;
                        impacts.push(format!(r#"{{"column":{},"long_run":{},"estimate":{:?},"sd":{:?},"rejected":{}}}"#,j,long,imp.estimate,imp.sd,imp.rejected));
                    }
                }
            }
            println!(
                r#"{{"observations":{},"balanced":{},"coef":{:?},"raw":{:?},"covariance":{:?},"sigma2":{},"variance_ratio":{},"impacts":[{}]}}"#,
                fit.observations,
                fit.balanced,
                fit.coef,
                fit.raw,
                fit.covariance,
                fit.sigma2,
                fit.variance_ratio,
                impacts.join(",")
            );
        }
        Some("local") if a.len() == 6 => {
            let (width, data) = read(&a[5])?;
            if width < 4 {
                return Err("expected east,north,y,x...".into());
            }
            let mut xy = vec![];
            let mut y = vec![];
            let mut x = vec![];
            for r in data.chunks(width) {
                xy.push([r[0], r[1]]);
                y.push(r[2]);
                x.extend_from_slice(&r[3..])
            }
            let fit = mgwr(
                &xy,
                &x,
                &y,
                LocalOptions {
                    min_neighbors: a[2].parse()?,
                    max_neighbors: a[3].parse()?,
                    quantile: if a[4] == "mean" {
                        None
                    } else {
                        Some(a[4].parse()?)
                    },
                    tolerance: 1e-6,
                    max_sweeps: 100,
                },
            )?;
            println!(
                r#"{{"bandwidths":{:?},"sweeps":{},"converged":{},"coefficients":{:?},"residuals":{:?}}}"#,
                fit.bandwidths, fit.sweeps, fit.converged, fit.coefficients, fit.residuals
            );
        }
        Some("--help") => println!("{HELP}"),
        _ => return Err(HELP.into()),
    }
    Ok(())
}
