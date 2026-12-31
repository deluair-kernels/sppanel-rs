use sppanel_core::{LagPlan, Weights};
use std::{hint::black_box, time::Instant};
fn main() {
    let bytes = std::fs::read("panel.bin").unwrap();
    let v: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|a| f64::from_le_bytes(*a))
        .collect();
    let (n, t) = (v[0] as usize, v[1] as usize);
    let w = Weights::new(
        v[2..2 + 4 * n]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|js| js.iter().map(|&j| (j as usize, 1.)).collect())
            .collect(),
    )
    .unwrap();
    let (y, x) = v[2 + 4 * n..].split_at(n * t);
    let plan = LagPlan::new(&w);
    if n >= 8 && n * t >= 131072 {
        plan.prepare_parallel();
    }
    let start = Instant::now();
    let fit = black_box(&plan).fit(black_box(y), black_box(x)).unwrap();
    let ns = start.elapsed().as_nanos();
    println!(
        "RESULT {} {:.17e} {:.17e} {:.17e}",
        ns as f64 * 1e-9,
        fit.beta,
        fit.rho,
        fit.sigma2
    );
}
