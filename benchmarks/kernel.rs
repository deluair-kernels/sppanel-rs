use sppanel_core::Weights;
use std::{hint::black_box, time::Instant};
fn main() {
    let d = 128;
    let n = d * d;
    let w = Weights::new(
        (0..n)
            .map(|i| {
                vec![
                    ((i + n - d) % n, 1.),
                    (i / d * d + (i + 1) % d, 1.),
                    ((i + d) % n, 1.),
                    (i / d * d + (i + d - 1) % d, 1.),
                ]
            })
            .collect(),
    )
    .unwrap();
    let mut a = vec![0.; n];
    let mut b = a.clone();
    for run in 0..10 {
        a.fill(0.);
        a[0] = 1.;
        let t = Instant::now();
        for _ in 0..24 {
            w.lag(black_box(&a), &mut b);
            std::mem::swap(&mut a, &mut b)
        }
        let ns = t.elapsed().as_nanos();
        if run > 0 {
            println!("{} {:.17e}", ns, a[0]);
        }
    }
}
