use sppanel_core::*;
use std::{env, fs};
const HELP:&str="sppanel panel lag|durbin|error fe|re static|dynamic N edges.csv panel.csv [draws] [--se=hc0|hc1|hc2|hc3|crv1|crv2|crv3|hac:L|joint:L|wild:B]\nsppanel local min max mean|quantile points.csv\nSelect CSV headers or JSON object fields with path::column1,column2,...";
type Output<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn number(cell: &str) -> Output<f64> {
    let cell = cell.trim();
    if ["", ".", "NA", "N/A", "NaN", "null"]
        .iter()
        .any(|s| cell.eq_ignore_ascii_case(s))
    {
        return Ok(f64::NAN);
    }
    let x: f64 = cell.parse()?;
    if !x.is_finite() {
        return Err("infinite value".into());
    }
    Ok(x)
}
fn read(input: &str) -> Output<(usize, Vec<f64>)> {
    let (path, columns) = input
        .split_once("::")
        .map_or((input, vec![]), |(p, c)| (p, c.split(',').collect()));
    let mut data = vec![];
    let mut width = columns.len();
    if path.ends_with(".json") {
        use serde_json::Value;
        let rows: Vec<Value> = serde_json::from_slice(&fs::read(path)?)?;
        for row in rows {
            let start = data.len();
            let mut push = |v: &Value| -> Output<()> {
                data.push(match v {
                    Value::Null => f64::NAN,
                    Value::String(s) => number(s)?,
                    _ => v.as_f64().ok_or("expected numeric field")?,
                });
                Ok(())
            };
            if columns.is_empty() {
                for v in row.as_array().ok_or("select JSON fields with ::y,x")? {
                    push(v)?;
                }
            } else {
                for &key in &columns {
                    push(row.get(key).ok_or("missing JSON field")?)?;
                }
            }
            if width == 0 {
                width = data.len() - start;
            }
            if width == 0 || data.len() - start != width {
                return Err("ragged JSON".into());
            }
        }
    } else {
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(!columns.is_empty())
            .trim(csv::Trim::All)
            .from_path(path)?;
        let headers = reader.headers()?;
        let mut ids = vec![];
        if columns.is_empty() {
            ids.extend(0..headers.len());
        } else {
            for col in columns {
                let mut matches = headers.iter().enumerate().filter(|(_, s)| *s == col);
                ids.push(matches.next().ok_or("unknown column")?.0);
                if matches.next().is_some() {
                    return Err("ambiguous CSV column".into());
                }
            }
        }
        width = ids.len();
        let mut row = csv::StringRecord::new();
        while reader.read_record(&mut row)? {
            for &i in &ids {
                data.push(number(&row[i])?);
            }
        }
    }
    if data.is_empty() {
        return Err("empty input".into());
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
    let mut a: Vec<_> = env::args().collect();
    let se = a
        .last()
        .and_then(|s| s.strip_prefix("--se="))
        .map(String::from);
    if se.is_some() {
        if a.get(1).map(String::as_str) != Some("panel") {
            return Err(HELP.into());
        }
        a.pop();
    }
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
            let panel = Panel {
                w: &w,
                y: &y,
                x: &x,
                p: width - 1,
            };
            let spec = Spec {
                model,
                effects,
                dynamic,
            };
            let mut robust = "null".to_string();
            let fit = if let Some(s) = se {
                let method = match s.as_str() {
                    "hc0" => Inference::Hc0,
                    "hc1" => Inference::Hc1,
                    "hc2" => Inference::Hc2,
                    "hc3" => Inference::Hc3,
                    "crv1" => Inference::Crv1,
                    "crv2" => Inference::Crv2,
                    "crv3" => Inference::Crv3,
                    v if v.starts_with("hac:") => Inference::Hac(v[4..].parse()?),
                    v if v.starts_with("joint:") => Inference::JointHac(v[6..].parse()?),
                    v if v.starts_with("wild:") => Inference::Wild {
                        draws: v[5..].parse()?,
                        seed: 42,
                    },
                    _ => return Err(HELP.into()),
                };
                let (f, r) = panel.fit_robust(spec, method)?;
                robust=serde_json::json!({"method":s,"joint":r.joint,"covariance":r.covariance,"se":r.standard_errors}).to_string();
                f
            } else {
                panel.fit(spec)?
            };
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
                r#"{{"robust":{},"condition_number":{},"log_likelihood":{},"observations":{},"balanced":{},"coef":{:?},"raw":{:?},"covariance":{:?},"sigma2":{},"variance_ratio":{},"impacts":[{}]}}"#,
                robust,
                fit.condition_number,
                fit.log_likelihood,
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
            let mut retained = vec![];
            for (id, r) in data.chunks(width).enumerate() {
                if r.iter().any(|v| v.is_nan()) {
                    continue;
                }
                retained.push(id);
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
                r#"{{"retained_rows":{:?},"cv_loss":{:?},"bandwidths":{:?},"sweeps":{},"converged":{},"coefficients":{:?},"residuals":{:?}}}"#,
                retained,
                fit.cv_loss,
                fit.bandwidths,
                fit.sweeps,
                fit.converged,
                fit.coefficients,
                fit.residuals
            );
        }
        Some("--help") => println!("{HELP}"),
        _ => return Err(HELP.into()),
    }
    Ok(())
}
