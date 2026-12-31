# Codebase ledger

## Verified 2026-12-30, local release

| Path | Responsibility and invariants |
|---|---|
| crates/sppanel-core/src/lib.rs | Validated row-normalized sparse weights, compact equal-weight degree-four storage, Cholesky solve and deterministic sampling. The unchecked gather relies on immutable validated indices and an asserted input length. |
| crates/sppanel-core/src/panel.rs | Within and between cross-products polynomial in the spatial parameter, profile QML, balanced FE and gap-aware score corrections, trace moments and impact simulation. Temporal lags never bridge missing periods. |
| crates/sppanel-core/src/local.rs | KD-tree queries, partial-residual bandwidth selection and mean or quantile backfitting. Neighbor counts exclude the focal observation. |
| crates/sppanel-cli/src/main.rs | Headerless numeric CSV to JSON. Coefficients and covariance use the order in README. |
| benchmarks | In-process Rust and Clang kernels, SciPy reference, parity harness and measured results. |

`scripts/verify.sh` exited 0. Formatting, Clippy with warnings denied, release build and three Rust tests passed. The tests cover row normalization, islands, invalid edges, compact storage, masking and positive-definite solves.

`benchmarks/check.py` compared 24 combinations of model, effects, dynamics and missingness with dense NumPy/SciPy fits on Grunfeld observations. The RE reference explicitly compares the zero-variance boundary after an interior optimizer missed it. Checks cover correction scores, immediate and long-run matrix impacts, repeatable dispersion, local weighted slopes, quantile loss minima, bandwidth choice and a converged multivariate backfit. A coordinate reused as a predictor reached the sweep cap in development. Always inspect convergence.

Each of the three kernels matched the analytic return probability on all nine measured runs. [Timing receipt](../benchmarks/results.json). No hosted workflows or runner artifacts tracked.

Open validation limits include large-graph stochastic trace error, selective missingness, simulation coverage and end-to-end large parcel timings. Dense checks use the same statistical assumptions as the library.

## Verified 2026-12-31, empirical upgrade

The 2026-12-30 timing and headerless-only CLI entries above are historical. The release profile already used optimization level 3, fat LTO and one codegen unit. Native tuning belongs to the local benchmark build.

| Path | Current behavior and verification |
|---|---|
| data/MANIFEST.md | State production joined to R state centers. All staged industry return dates, headers and values checked against the October 2026 French archive. Both committed input hashes checked locally. |
| benchmarks/prepare.py | Four directed neighbors from spherical state distances or pre-2005 return correlations. Binary files are unit-major. CSV observations are time-major. Generated files live under target and can be reconstructed from Git. |
| crates/sppanel-core/src/lag.rs | LagPlan caches graph traces for a balanced single-predictor FE lag fit. Shifted cross-products with four accumulation lanes. Rayon splits large inputs into four unit blocks. The general panel CLI supplies the independent point comparison. |
| crates/sppanel-core/src/panel.rs | Reuses normal-equation storage, skips unused lags and solves the FE lag and Durbin profile score. Differentiates the cross-product polynomial and RE variance weights analytically. Missing predictors exclude the equation. A finite response still supplies the following lag. The scaled SVD rejects singular or poorly conditioned designs. |
| crates/sppanel-core/src/panel/inference.rs | Conditional HC, unit-cluster, Bartlett and wild-cluster covariance at raw parameters. Joint date-score HAC requires balanced FE. The impact simulator continues to use model covariance. |
| crates/sppanel-core/src/local.rs | Scoped KD-tree queries from 4,096 locations. Exhaustive bandwidth selection for up to 33 candidates. Reports final CV losses. The 1986 Produc mean and median examples both converged. |
| crates/sppanel-cli/src/main.rs | Named CSV and JSON object projection, numeric arrays, missing fields and retained local row IDs. Manual state-panel checks covered CSV and JSON equivalence, a null predictor, unknown column and duplicate predictor rejection. |
| benchmarks/measure.py | Nine fresh processes per reported engine and panel, rotating engine order. Replaces the unequal index-width synthetic comparison. Run explicitly to refresh results. Local verification preserves the receipt. |

`scripts/verify.sh` exited 0. The existing 24 dense Grunfeld comparisons and three Rust tests passed. The empirical checks independently recompute direct and total impacts, information and joint HAC on both panels. State checks also compare all four HC and three CRV estimates, conditional HAC and seeded wild repeatability. The receipt checks recompute all medians and parity errors. The matched-score threshold is 1e-10. The separate Stata optimizer check uses 1e-8. No hosted workflows.

### Open limits, 2026-12-31

- High for inference. The gap correction, dynamic RE initial conditions and robustness under endogenous missingness lack coverage studies. The conditional sandwich and wild bootstrap omit spatial-parameter uncertainty. The SVD diagnoses identification and rejects aliases. It does not select a reduced model.
- Medium for benchmarking. The [receipt](../benchmarks/results.json) covers the balanced lag kernel. The Stata built-in state fit differs by 4.767e-9. The long built-in run was interrupted and has no median. A diagnostic grid option outside Stata's supported range was removed. The long Stata comparison uses Mata. Clang remains faster for the large compute median and both wall medians. The 10× target is unmet for large-panel Python and small-panel Mata.
- Medium for scaling. Many different masks, stochastic traces on large graphs and O(NK) neighbor storage remain constraints. Large-panel fitting does not establish MGWR throughput. No measured splm, spreg or mgwr package comparisons.
