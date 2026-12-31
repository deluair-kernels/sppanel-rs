# sppanel-rs

Spatial panel quasi-maximum likelihood, spillover decomposition and multiscale local regression in Rust.

## State production and industry returns

[Data provenance, vintages and checksums](data/MANIFEST.md) · [Preparation](benchmarks/prepare.py) · [Fits and timing samples](benchmarks/results.json)

The state model relates log gross state product to log non-agricultural payroll employment, unit fixed effects and neighboring log output. Each state gives equal weight to the four closest state centers by spherical distance. The directed graph covers 48 states over 1970–1986.

The stress model relates daily industry returns to the previous trading day's own return and contemporaneous returns of the four most correlated industries. Correlations use 2000–2004 only. The graph stays fixed over 2005–2026. The benchmark treats yesterday's return as a supplied regressor and reports the uncorrected within fit. These are conditional associations. Common shocks, simultaneity and the choice of neighbors preclude a causal interpretation.

| Panel | Rows | Slope β | Spatial ρ | HAC SE of β | Direct | Indirect | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| states | 816 | 0.779075 | 0.284558 | 0.021527 | 0.793843 | 0.295099 | 1.088942 |
| industry | 269,108 | 0.001911 | 0.802710 | 0.004201 | 0.002197 | 0.007489 | 0.009687 |

The state model's direct elasticity exceeds the fitted slope because feedback paths can return to the originating state. The indirect effect sums the responses elsewhere, averaged across origins. HAC uses joint date scores with three Bartlett lags. Only 17 years are available for the state calculation. The industry slope is smaller than its HAC standard error.

For a local example, the 1986 cross-section uses log(gsp/emp), an intercept and the centered unemployment rate. An orthographic projection about the mean state direction supplies planar coordinates. Searching 16–40 neighbors selected 23 for the intercept and 40 for unemployment in 10 sweeps. The latter reaches the search limit. An intercept-only local median selected 23 neighbors in two sweeps.

## Reproduce

Run from the repository root with a current stable Rust toolchain and a Python environment containing NumPy and pandas.

```sh
cargo build --release --locked
python3 benchmarks/prepare.py
target/release/sppanel panel lag fe static 48 target/states/edges.csv target/states/panel.csv::y,x 2000 --se=joint:3
target/release/sppanel panel lag fe static 49 target/industry/edges.csv target/industry/panel.csv::y,x 2000 --se=joint:3
target/release/sppanel local 16 40 mean target/states/local.csv::east,north,log_output_per_worker,one,unemp_centered
target/release/sppanel local 16 40 0.5 target/states/local.csv::east,north,log_output_per_worker,one
```

### Inputs and output

- Use headerless numeric CSV or a JSON array of row arrays. Append `::field1,field2,...` to select and order fields from a CSV with headers or a JSON array of objects. CSV quoting is supported. Blank cells, dots, NA, N/A, NaN and null indicate missing values. Infinity is rejected.
- `panel lag|durbin|error fe|re static|dynamic N edges observations [draws] [--se=...]` takes directed edges `i,j,weight` with zero-based unit indices. Weights must be positive. Rows are normalized, islands remain zero, and duplicate edges and self-links are rejected.
- Supply observations `y,x1,...,xp` in time-major order with one slot per unit per date. Use a missing response for an absent unit-date. Any missing predictor excludes the current equation. An observed response can still supply the following temporal lag. FE requires at least two usable dates per unit, RE one. Omit time-invariant FE predictors and collinear spatial lags.
- Output orders slopes, Durbin slopes, temporal lag and spatial parameter, omitting unused terms. `raw` precedes bias correction. Covariance matrices are row-major. `sigma2`, log likelihood and inference refer to the raw fit. Impacts and simulation SDs follow direct, indirect, total order. The CLI uses seed 42.
- `local min max mean|quantile points` takes projected `east,north,y,x1,...,xp`. Add a column of ones for an intercept. Missing rows are omitted and `retained_rows` gives zero-based source positions. Coefficients are row-major by location then predictor. Check `converged` and the final leave-one-out losses.

### Inference

Model-based covariance uses the analytic observed information of the concentrated likelihood, including the interior RE variance ratio. At zero random variance the fit conditions on that boundary. The default Monte Carlo draws use this covariance, even with an additional robust estimate.

| Option | Returned in `robust` |
|---|---|
| `--se=joint:L` | Balanced FE only. Joint slope and spatial covariance from date scores projected off the variance score, Bartlett lag L. |
| `--se=hc0` through `hc3` | Conditional slope sandwich. HC1 scales by observations over residual degrees of freedom. HC2 and HC3 account for leverage including absorbed FE. |
| `--se=crv1` through `crv3` | Conditional slopes clustered by unit. CRV1 uses finite-sample scaling, CRV2 inverse square-root cluster leverage adjustment and CRV3 inverse adjustment with (G−1)/G scaling. |
| `--se=hac:L` | Conditional slope scores summed by date, Bartlett lag L. |
| `--se=wild:B` | Conditional wild cluster bootstrap covariance with B Rademacher draws, one sign per unit. |

Conditional estimates hold ρ and the variance ratio fixed in the transformed regression. They exclude uncertainty from estimating those parameters and from dynamic bias correction. They cannot replace joint inference for spillovers. Small cluster counts, short time spans and estimated graphs require additional validation.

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

For repeated one-regressor balanced SAR fits, `LagPlan::new(&w).fit(&y, &x)` accepts **unit-major** contiguous time series. It returns only β, ρ and innovation variance.

Construct `Weights::new` from one adjacency list per unit. Pass `Panel { w, y, x, p }` with borrowed slices and predictor count. For a local fit, call `mgwr(xy, x, y, options)` with `LocalOptions` and one coordinate pair per observation.

## Estimation

The lag and Durbin equations are

```text
(I − ρW)yₜ = γyₜ₋₁ + Xₜβ + WXₜθ + α + εₜ.
```

Lag sets θ to zero. Static sets γ to zero. The error specification filters the regression residual instead, using (I − ρW)(yₜ − γyₜ₋₁ − Xₜβ) = α + εₜ. Unit effects enter after filtering. RE integrates a Gaussian random intercept with variance ratio q. Its per-unit precision factor is I − q11′/(1 + qTᵢ). Dynamic RE conditions on initial observations and assumes independence of the intercept and initial conditions.

Balanced FE uses the within transformation, T − 1 log determinants and residual variance RSS/[N(T − 1)] for T usable periods. For stable dynamic FE the leading [Lee and Yu correction](https://web.pdx.edu/~crkl/WISE/SEAUG/papers/Lee_Yu_RSUE09.pdf) adds inverse observed profile information times a score adjustment. With S = I − ρW and R = [(1 − γ)I − ρW]⁻¹, the γ and ρ entries are tr(R) and tr(WR − WS⁻¹). For filtered errors they are N/(1 − γ) and zero. Exogenous slope entries are zero.

**Unbalanced FE is an extension.** Each date masks absent rows and columns without rescaling the remaining weights. The log Jacobian weights diagonal matrix-log entries by 1 − 1/Tᵢ. Dynamic correction propagates prior innovations across observed dates, resetting after gaps. This assumes exogenous missingness. Dense parity checks verify the calculation. Its statistical properties under selective attrition are unverified.

[Elhorst's impact decomposition](https://pure.rug.nl/ws/portalfiles/portal/589234578/s10037_021_00163_w.pdf) uses S⁻¹(βⱼI + θⱼW) for immediate effects and R in place of S⁻¹ for long-run effects. Direct is mean diagonal, total is mean row sum, indirect is the difference. Spatial error correlation alone creates no mean spillover. Impacts use the full supplied graph. Joint Gaussian coefficient draws use the inverse analytic profile Hessian. Dispersion excludes trace approximation error and conditions on admissible draws. Rejections are reported.

[Multiscale GWR](https://asu.elsevierpure.com/en/publications/multiscale-geographically-weighted-regression-mgwr/) cycles through predictor partial residuals. A planar KD-tree caches the nearest K other locations. For up to 33 candidate counts each predictor uses exhaustive search. Wider intervals use integer golden-section search with a final exhaustive bracket. Both use leave-one-out squared or pinball loss, and adaptive bisquare weights. The final fit includes the focal observation. Quantile updates select a weighted breakpoint of residual/predictor ratios, reversing the quantile contribution for negative predictors.

## Same-host benchmarks

Apple M4, macOS arm64, Rust 1.101.0 with native CPU tuning, Apple Clang 21.0.0 with `-O3 -mcpu=native`, Python 3.12.13, R 4.6.2 and StataNow 19.5 SE. The [receipt](benchmarks/results.json) stores all nine samples per row. Medians use seconds internally. The maximum absolute difference covers β, ρ and innovation variance across all samples relative to the first Rust fit.

| Panel | Engine | Compute ms | Wall ms | Compute / Rust | Max abs diff |
|---|---|---:|---:|---:|---:|
| states | Rust | 0.012708 | 8.557 | 1.00× | 0.000e+00 |
| states | Clang | 0.021709 | 5.105 | 1.71× | 1.477e-14 |
| states | Python | 0.149000 | 101.158 | 11.72× | 2.143e-14 |
| states | R | 0.195980 | 103.224 | 15.42× | 2.121e-14 |
| states | Stata Mata | 0.075000 | 681.298 | 5.90× | 2.076e-14 |
| states | Stata spxtregress | 243.000000 | 930.611 | 19121.81× | 4.767e-09 |
| industry | Rust | 0.232875 | 9.094 | 1.00× | 0.000e+00 |
| industry | Clang | 0.194542 | 4.608 | 0.84× | 6.328e-15 |
| industry | Python | 0.834417 | 99.897 | 3.58× | 6.328e-15 |
| industry | R | 6.865025 | 110.489 | 29.48× | 6.328e-15 |
| industry | Stata Mata | 13.000000 | 935.567 | 55.82× | 6.328e-15 |

Each fresh process loads the same prepared observations. Rust, C, NumPy/SciPy, base R and Mata time the balanced one-predictor FE spatial lag fit in process. The timer covers centering, spatial multiplication, cross-products and the profile score solve. Graph setup and worker initialization fall outside compute time. Rust and C use the same 32-bit neighbor layout, four tasks on the large panel, one on the small panel, and 256 power moments. Rust uses a shifted single pass and C uses two passes. Python, R and Mata use eigenvalues. Numerical library thread limits are one. This is a comparison of these implementations, without timings for splm, spreg or mgwr.

Wall time includes launch, imports, loading, graph setup, output and exit. Rust, C, Python and R read binary arrays. Stata imports CSV. Stata timers use `timer on 1`. To clear timer resolution, the small Mata process fits 200 times and divides compute time by 200. Its wall time covers the whole batch.

[Stata spxtregress](https://www.stata.com/manuals/spspxtregress.pdf) includes optimization, inference and reporting. Its compute ratio measures a broader job. Its state estimate differs by 4.767 × 10⁻⁹, above the 10⁻¹⁰ target for the matched score implementations. The full long-panel command did not yield a timing series. The industry Stata row uses Mata. Clang won the large-panel compute comparison and both wall comparisons. The 10× target was missed against Python on the large panel and Mata on the states.

## Limits and local verification

- The scaled design SVD rejects rank loss and condition numbers above 10⁶. It never silently assigns unidentified coefficients. Scale predictors. The profile uses cross-products, Cholesky solves and an interior optimum. FE lag and Durbin use score bisection. Other profiles use bounded golden-section search. Multimodal objectives can defeat these searches.
- Spatial search uses |ρ| < 0.9. Dynamic lag and Durbin require |γ| + |ρ| < 1. Long-run series require |ρ/(1 − γ)| ≤ 0.9. Log determinants and inverse series truncate at order 256. Traces use basis vectors through 128 units and 64 deterministic Rademacher probes above that. Many distinct missingness masks can be expensive.
- Local neighbor storage is O(NK). Ties break by input index. The CLI stops at 100 sweeps or relative tolerance 10⁻⁶. Quantile updates are componentwise. Local collinearity or changes in bandwidth can prevent convergence.
- `./scripts/verify.sh` runs formatting, Clippy, release builds, Rust tests, a native C build, empirical receipt checks and dense NumPy/SciPy comparisons on the statsmodels Grunfeld panel. It uses `SPPANEL_PYTHON`, the staged scientific environment or uv. The Grunfeld graph and feature coordinates are numerical checks only.
- On an Apple Silicon host with Stata SE, Rscript and the scientific Python environment, run `python3 benchmarks/measure.py` to replace the receipt. Set `STATA` to override the executable. Update the README from the printed table before verification. Ordinary verification preserves measured timings.

MIT license for code. See the [manifest](data/MANIFEST.md) for input sources.
