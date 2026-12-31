"""Same-host sparse kernel and independent dense estimator checks."""

import json
import math
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, sparse
from statsmodels.datasets import grunfeld


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def kernel():
    d = 128
    n = d * d
    i = np.arange(n)
    col = np.column_stack(
        [(i - d) % n, (i + d) % n, i // d * d + (i + 1) % d, i // d * d + (i - 1) % d]
    )
    w = sparse.csr_matrix(
        (np.full(n * 4, 0.25), col.ravel(), np.arange(n + 1) * 4), shape=(n, n)
    )
    w.sort_indices()
    expected = math.comb(24, 12) ** 2 / 4**24
    results = {}

    def record(name, runs):
        assert len(runs) == 9
        assert all(s == expected for _, s in runs), (name, runs, expected)
        ns = [t for t, _ in runs]
        results[name] = dict(
            ns=ns, median_ns=statistics.median(ns), checksum=runs[0][1]
        )

    for name, exe in [("rust", "target/release/kernel"), ("clang", "target/reference")]:
        lines = [line.split() for line in output(exe).splitlines()]
        record(name, [(int(t), float(s)) for t, s in lines])
    runs = []
    for _ in range(10):
        x = np.zeros(n)
        x[0] = 1
        start = time.perf_counter_ns()
        for _ in range(24):
            x = w @ x
        runs.append((time.perf_counter_ns() - start, float(x[0])))
    record("scipy", runs[1:])
    speedup = {
        k: results[k]["median_ns"] / results["rust"]["median_ns"]
        for k in ("clang", "scipy")
    }
    return dict(
        workload="24 CSR lags, 128x128 periodic rook lattice, unit impulse",
        warmup=1,
        host=platform.platform(),
        arch=platform.machine(),
        rust=output("rustc", "-V"),
        clang=output("clang", "--version").splitlines()[0],
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        results=results,
        rust_speedup=speedup,
    )


def run(*args):
    return json.loads(output("target/release/sppanel", *map(str, args)))


def dense(data, w, model, effects, dynamic):
    n = len(w)
    active = np.isfinite(data[:, :, 0])
    if dynamic:
        active[1:] &= active[:-1].copy()
        active[0] = False
    counts = active.sum(axis=0)
    fe = effects == "fe"
    df = active.sum() - n * int(fe)
    a = np.where(active[:, :, None], data, 0.0)
    graph = w * active[:, :, None] * active[:, None, :]
    y = a[:, :, :1]
    x = a[:, :, 1:]
    if model == "durbin":
        x = np.concatenate([x, graph @ x], axis=2)
    if dynamic:
        lag = np.where(active, np.roll(data[:, :, 0], 1, axis=0), 0.0)
        x = np.concatenate([x, lag[:, :, None]], axis=2)
    # Symmetric masks permit a weighted log determinant via eigendecomposition.
    eig, vectors = np.linalg.eigh(graph)
    weights = np.ones(n) - int(fe) / counts
    diag_weights = (vectors**2 * weights[None, :, None]).sum(axis=1)

    def profile(params, report=False):
        r = params[0]
        q = 0 if fe else np.expm1(params[1])
        transform = np.eye(n) - r * graph
        z = np.concatenate(
            [transform @ y, transform @ x if model == "error" else x], axis=2
        )
        theta = 1 if fe else 1 - (1 + q * counts) ** -0.5
        z = (z - (z.sum(axis=0) / counts[:, None]) * np.asarray(theta).reshape(-1, 1))[
            active
        ]
        b = np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=None)[0]
        var = np.square(z[:, 0] - z[:, 1:] @ b).sum() / df
        if report:
            return np.r_[b, r], var, q
        return (df * np.log(var) + np.log1p(q * counts).sum()) / 2 - (
            diag_weights * np.log1p(-r * eig)
        ).sum()

    bounds = [(-0.9, 0.9)] + ([] if fe else [(0, 18)])
    fit = optimize.minimize(
        profile,
        [0.0] if fe else [0.0, 1.0],
        method="Powell",
        bounds=bounds,
        options=dict(xtol=1e-10, ftol=1e-13),
    )
    assert fit.success
    if not fe:
        boundary = optimize.minimize_scalar(
            lambda r: profile([r, 0.0]),
            bounds=bounds[0],
            method="bounded",
            options={"xatol": 1e-11},
        )
        if boundary.fun < fit.fun:
            return profile([boundary.x, 0.0], True)
    return profile(fit.x, True)


def gap_score(data, w, g, r, error):
    active = np.isfinite(data[:, :, 0])
    active[1:] &= active[:-1].copy()
    active[0] = False
    counts = active.sum(axis=0)
    state = np.zeros_like(w)
    dg = dr = 0.0
    for on in active[1:]:
        m = np.diag(on.astype(float))
        wt = m @ w @ m
        s = np.eye(len(w)) - r * wt
        prev = m @ state
        if error:
            dg += (np.diag(s @ prev) / counts).sum()
            state = g * prev + np.linalg.solve(s, m)
        else:
            dg += (np.diag(prev) / counts).sum()
            dr += (np.diag(wt @ np.linalg.solve(s, g * prev)) / counts).sum()
            state = np.linalg.solve(s, m + g * prev)
    return dg, dr


def parity(folder):
    frame = grunfeld.load_pandas().data.sort_values(["year", "firm"])
    n = frame.firm.nunique()
    data = np.log(frame[["invest", "value", "capital"]].to_numpy()).reshape(-1, n, 3)
    w = np.roll(np.eye(n), 1, axis=1)
    w = (w + w.T) / 2
    edges, panel, points = (folder / name for name in ("edges", "panel", "points"))
    i, j = np.nonzero(w)
    np.savetxt(edges, np.c_[i, j, w[i, j]], delimiter=",")
    for missing in (False, True):
        if missing:
            data[5, 2] = np.nan
            data[9, 4] = np.nan
        np.savetxt(panel, data.reshape(-1, 3), delimiter=",")
        for model in ("lag", "durbin", "error"):
            for effects in ("fe", "re"):
                for dynamic in (False, True):
                    args = (
                        "panel",
                        model,
                        effects,
                        "dynamic" if dynamic else "static",
                        n,
                        edges,
                        panel,
                        128,
                    )
                    fit = run(*args)
                    assert fit["balanced"] == (not missing)
                    b, var, q = dense(data, w, model, effects, dynamic)
                    np.testing.assert_allclose(fit["raw"], b, atol=3e-6)
                    np.testing.assert_allclose(
                        [fit["sigma2"], fit["variance_ratio"]],
                        [var, q],
                        atol=3e-6,
                        rtol=2e-5,
                    )
                    if dynamic and effects == "fe":
                        score = np.zeros_like(b)
                        g, r = b[-2:]
                        if missing:
                            score[-2:] = gap_score(data, w, g, r, model == "error")
                        elif model == "error":
                            score[-2] = n / (1 - g)
                        else:
                            inv = np.linalg.inv((1 - g) * np.eye(n) - r * w)
                            score[-2] = np.trace(inv)
                            score[-1] = np.trace(
                                w @ (inv - np.linalg.inv(np.eye(n) - r * w))
                            )
                        b += np.reshape(fit["covariance"], (len(b), -1)) @ score
                        np.testing.assert_allclose(fit["coef"], b, atol=4e-6)
                    v = fit["coef"]
                    for imp in fit["impacts"]:
                        k = imp["column"]
                        r = 0 if model == "error" else v[-1]
                        g = v[-2] if imp["long_run"] else 0
                        theta = v[2 + k] if model == "durbin" else 0
                        m = np.linalg.solve(
                            (1 - g) * np.eye(n) - r * w, v[k] * np.eye(n) + theta * w
                        )
                        direct, total = np.trace(m) / n, m.sum() / n
                        np.testing.assert_allclose(
                            imp["estimate"], [direct, total - direct, total], atol=1e-10
                        )
                        assert np.isfinite(imp["sd"]).all() and imp["sd"][0] > 0
                    assert fit == run(*args)
    # Observed feature-space coordinates, no claim of geographic adjacency.
    xy = np.log(frame[["value", "capital"]].to_numpy())
    y = np.log(frame.invest.to_numpy())
    x = xy[:, 0] - xy[:, 0].mean()
    np.savetxt(points, np.c_[xy, y, x], delimiter=",")
    dist = ((xy[:, None] - xy) ** 2).sum(axis=2)
    for mode in ("mean", "0.35"):
        f = run("local", 20, 20, mode, points)
        assert f["converged"]
        for i, d in enumerate(dist):
            ix = np.argsort(d)[:21]
            weights = (1 - d[ix] / (d[ix[-1]] * 1.0000001)) ** 2
            if mode == "mean":
                b = (weights * x[ix]) @ y[ix] / ((weights * x[ix]) @ x[ix])
            else:

                def loss(b):
                    r = y[ix] - b * x[ix]
                    return weights @ np.maximum(0.35 * r, -0.65 * r)

                b = min(y[ix] / x[ix], key=loss)
            np.testing.assert_allclose(f["coefficients"][i], b, atol=1e-9)
    order = np.argsort(dist, axis=1)
    losses = {}
    for k in range(16, 23):
        ix = order[:, 1 : k + 1]
        d = np.take_along_axis(dist, ix, axis=1)
        wt = (1 - d / (d[:, [-1]] * 1.0000001)) ** 2
        slopes = (wt * x[ix] * y[ix]).sum(axis=1) / (wt * x[ix] ** 2).sum(axis=1)
        losses[k] = np.square(y - x * slopes).sum()
    assert run("local", 16, 22, "mean", points)["bandwidths"] == [
        min(losses, key=losses.get)
    ]
    time_x = frame.year.to_numpy() - frame.year.mean()
    np.savetxt(points, np.c_[xy, y, np.ones(len(y)), time_x], delimiter=",")
    converged = run("local", 50, 150, "mean", points)
    assert converged["converged"]
    coeff = np.asarray(converged["coefficients"]).reshape(-1, 2)
    for j, k in enumerate(converged["bandwidths"]):
        ix = order[:, : k + 1]
        d = np.take_along_axis(dist, ix, axis=1)
        wt = (1 - d / (d[:, [-1]] * 1.0000001)) ** 2
        reg = [np.ones(len(y)), time_x][j]
        partial = np.asarray(converged["residuals"]) + reg * coeff[:, j]
        expected = (wt * reg[ix] * partial[ix]).sum(axis=1) / (wt * reg[ix] ** 2).sum(
            axis=1
        )
        np.testing.assert_allclose(coeff[:, j], expected, atol=1e-4)
    np.savetxt(points, np.c_[xy, y, np.ones(len(y)), x], delimiter=",")
    f = run("local", 18, 48, "mean", points)
    assert all(18 <= k <= 48 for k in f["bandwidths"])
    np.testing.assert_allclose(
        np.array(f["coefficients"]).reshape(-1, 2) @ [1, 0]
        + x * np.array(f["coefficients"])[1::2]
        + f["residuals"],
        y,
        atol=1e-10,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        parity(Path(tmp))
    results = kernel()
    Path("benchmarks/results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["rust_speedup"]))
