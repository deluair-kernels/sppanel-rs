# Empirical inputs

Verified 2026-12-31. Counts exclude headers. SHA-256 covers the bytes in Git.

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| Produc.csv | 816 | 13 | `7d8df3c1f203db3169b4c62b8fdc9c45103f07393a19db603d2d825141fa7678` |
| ff49.csv.gz | 6,748 | 50 | `7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817` |

## State production

[Produc](https://search.r-project.org/CRAN/refmans/plm/html/Produc.html), extracted from R package plm 2.6-7, contains 11 fields for 48 states, 1970–1986. The series come from the Baltagi panel data supplements. Two additional fields, lon and lat in degrees, are the [state.center](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/state.html) points in R datasets 4.6.2. These approximate state locations. Preserve the source spelling TENNESSE in the stored key. Correct it only for the join.

```r
data(Produc, package="plm")
s = match(sub("TENNESSE$", "TENNESSEE", gsub("_", " ", Produc$state)), toupper(state.name))
stopifnot(!anyNA(s))
d = data.frame(Produc, lon=state.center$x[s], lat=state.center$y[s])
write.csv(d[order(d$year,d$state),], "data/Produc.csv", row.names=FALSE)
```

## Industry returns

Kenneth R. French, [49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip), October 2026 CRSP vintage. The upstream ZIP retrieved 2026-12-31 had SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`. That URL rolls forward.

The staged file `/tmp/sota-data/ff49_daily_2000_2026.csv` has SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`. Repacked with `gzip -n -9`. Each row contains YYYYMMDD and 49 value-weighted returns as fractions. The dates and column order match the first daily table from 2000-01-03 through 2026-10-30. All 330,652 returns matched upstream percentages divided by 100 within 3 × 10⁻¹⁷. No missing sentinels occur in this window.

[Preparation](../benchmarks/prepare.py) uses the first 1,256 sessions to choose neighbors. The remaining 5,492 dates give 269,108 industry-days without resampling. The previous trading session supplies the lag, including for the first estimation day.
