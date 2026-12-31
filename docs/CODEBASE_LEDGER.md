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
