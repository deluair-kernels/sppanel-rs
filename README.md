# sppanel-rs

Spatial panel estimation, spillover inference and multiscale local regression in Rust. The library and CLI have no external Rust dependencies.

## Run

Build with a current stable Rust toolchain. Input files are numeric CSV without headers.

```sh
cargo build --release
target/release/sppanel panel durbin fe dynamic 100 edges.csv panel.csv 2000
target/release/sppanel local 32 256 mean points.csv
target/release/sppanel local 32 256 0.5 points.csv
```

- **Panel** accepts `lag|durbin|error`, `fe|re`, `static|dynamic`, unit count, edge file, observation file and optional Monte Carlo draw count. Each directed edge is `i,j,weight` with zero-based indices and positive weight. Rows are normalized. Islands remain zero. Duplicate edges and self-links are rejected.
- **Observations** are `y,x1,...,xp` in time-major order, one row per unit per period. Retain absent rows with `NaN` in the response and numeric or NaN covariates. A dynamic observation requires the immediately preceding response. FE needs at least two usable dates per unit. Omit time-invariant covariates for FE. A constant and its spatial lag can be collinear in Durbin models.
- **Panel JSON** lists slopes, Durbin slopes if present, temporal lag if present, then the spatial parameter. `raw` precedes bias correction. Covariance is flattened row-major. Impact estimates and simulation standard deviations follow direct, indirect, total order. The CLI uses seed 42.
- **Local** takes minimum and maximum neighbor counts, `mean` or a quantile strictly between zero and one, and rows `east,north,y,x1,...,xp`. Use projected coordinates. Supply a column of ones for an intercept. Coefficients are row-major by location then predictor. Check `converged` before use.

## Library

Add `sppanel-core = { path = "crates/sppanel-core" }` to the consuming package's dependencies, adjusting the relative path as needed.

```rust
use sppanel_core::{Effects, Fit, Impacts, Model, Panel, Result, Spec};

fn estimate(panel: Panel<'_>) -> Result<(Fit, Impacts)> {
    let fit = panel.fit(Spec {
        model: Model::Durbin,
        effects: Effects::Fixed,
        dynamic: true,
    })?;
    let first = panel.w.impacts(&fit, 0, true, 2000, 42)?;
    Ok((fit, first))
}
```

Construct `Weights::new` from one adjacency list per unit. Pass `Panel { w, y, x, p }` with borrowed slices and predictor count. For a local fit, call `mgwr(xy, x, y, options)` with `LocalOptions` and one coordinate pair per observation.

## Estimation

The lag and Durbin equations are

```text
(I − ρW)yₜ = γyₜ₋₁ + Xₜβ + WXₜθ + α + εₜ.
```

Lag sets θ to zero. Static sets γ to zero. The error specification filters the regression residual instead, using (I − ρW)(yₜ − γyₜ₋₁ − Xₜβ) = α + εₜ. Unit effects enter after filtering. RE integrates a Gaussian random intercept with variance ratio q. Its per-unit precision factor is I − q11′/(1 + qTᵢ). Dynamic RE conditions on initial observations and assumes independence of the intercept and initial conditions.

Balanced FE uses the within transformation, T − 1 log determinants and residual variance RSS/[N(T − 1)] for T usable periods. For stable dynamic FE the leading [Lee and Yu correction](https://web.pdx.edu/~crkl/WISE/SEAUG/papers/Lee_Yu_RSUE09.pdf) adds inverse observed profile information times a score adjustment. With S = I − ρW and R = [(1 − γ)I − ρW]⁻¹, the γ and ρ entries are tr(R) and tr(WR − WS⁻¹). For filtered errors they are N/(1 − γ) and zero. Exogenous slope entries are zero.

**Unbalanced FE is an extension.** Each date masks absent rows and columns without rescaling the remaining weights. The log Jacobian weights diagonal matrix-log entries by 1 − 1/Tᵢ. Dynamic correction propagates prior innovations across observed dates, resetting after gaps. This assumes exogenous missingness. Dense parity checks verify the calculation. Its statistical properties under selective attrition are unverified.

[Elhorst's impact decomposition](https://pure.rug.nl/ws/portalfiles/portal/589234578/s10037_021_00163_w.pdf) uses S⁻¹(βⱼI + θⱼW) for immediate effects and R in place of S⁻¹ for long-run effects. Direct is mean diagonal, total is mean row sum, indirect is the difference. Spatial error correlation alone creates no mean spillover. Impacts use the full supplied graph. Joint Gaussian coefficient draws use the inverse numerical profile Hessian. Dispersion excludes trace approximation error and conditions on admissible draws. Rejections are reported.

[Multiscale GWR](https://asu.elsevierpure.com/en/publications/multiscale-geographically-weighted-regression-mgwr/) cycles through predictor partial residuals. A planar KD-tree caches the nearest K other locations. Each predictor uses integer golden-section search with a final exhaustive bracket, leave-one-out squared or pinball loss, and adaptive bisquare weights. The final fit includes the focal observation. Quantile updates select a weighted breakpoint of residual/predictor ratios, reversing the quantile contribution for negative predictors.

## Measured kernel performance

[Raw timings and versions](benchmarks/results.json) on macOS arm64. Each sample applies 24 sparse lags on a 128 × 128 periodic rook lattice to a unit impulse. Nine timed samples follow one warmup per implementation. Construction, compilation and process startup are excluded.

| Implementation | Median ns | Median / Rust |
|---|---:|---:|
| Rust release | 253,292 | 1.00× |
| Clang -O3 | 356,000 | 1.41× |
| SciPy CSR | 832,209 | 3.29× |

The return probability equals binom(24,12)² / 4²⁴ = 0.025979075503585136 in binary64 across all runs. Rust packs four equal-weight neighbors as 32-bit indices. C uses native-size indices. Both reuse output buffers. SciPy allocates the product. These results cover only this regular sparse kernel. End-to-end parcel fitting and comparisons with Stata, R and Python mgwr remain unmeasured.

## Limits and verification

- Spatial search uses |ρ| < 0.9. Dynamic lag and Durbin require |γ| + |ρ| < 1. Long-run series require |ρ/(1 − γ)| ≤ 0.9. Search assumes a locally well-behaved profile. Scale predictors before fitting. Covariance is model-based.
- Matrix logarithms and inverses use power series through order 256. Up to 128 units, traces use basis vectors. Larger graphs use 64 fixed Rademacher probes. Many distinct missingness patterns increase runtime.
- Local neighbor storage is O(NK). Avoid K near N on large inputs. Collinearity and discrete bandwidth changes can prevent convergence. The CLI stops after 100 sweeps at relative tolerance 10⁻⁶. Quantile fitting is componentwise backfitting.
- Run `scripts/verify.sh` with Cargo, rustfmt, Clippy, Clang and uv. It regenerates the timing file and checks against NumPy/SciPy using the [Grunfeld panel](https://www.statsmodels.org/stable/datasets/generated/grunfeld.html). The ring graph and feature-space distances are numerical checks, without a geographic interpretation.

MIT licensed. Verification runs locally.
