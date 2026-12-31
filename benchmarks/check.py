"""Independent dense estimator checks."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import optimize
from statsmodels.datasets import grunfeld


def output(*args):
    return subprocess.check_output(args, text=True).strip()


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
        options={"xtol": 1e-10, "ftol": 1e-13},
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

                def loss(b, ix=ix, weights=weights):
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


def real_panels():
    from measure import digest, summarize, table
    from prepare import prepare

    receipt = json.loads(Path("benchmarks/results.json").read_text())
    assert receipt["runs"] >= 7 and set(receipt["cases"]) == {"states", "industry"}
    for file, sha in receipt["sha256"].items():
        assert digest(file) == sha and sha in Path("data/MANIFEST.md").read_text()
    assert table(receipt) in Path("README.md").read_text()
    for name, case in receipt["cases"].items():
        y, x, w = prepare(name)
        n, t = y.shape
        path = Path("target") / name
        assert (case["units"], case["periods"], case["rows"]) == (n, t, n * t)
        saved = case["fit"]
        ref = [*saved["coef"], saved["sigma2"]]
        engines = case["engines"]
        required = {"Rust", "Clang", "Stata Mata", "Python", "R"}
        if name == "states":
            required.add("Stata spxtregress")
        assert set(engines) == required
        baseline = engines["Rust"]["samples"][0]["estimate"]
        for engine, summary in engines.items():
            samples = summary["samples"]
            assert len(samples) == receipt["runs"]
            assert all(0 < s["compute_s"] < s["wall_s"] for s in samples)
            assert summarize(samples, baseline) == summary
            # Stata's built-in numerical optimizer stops at a different tolerance.
            limit = 1e-8 if engine == "Stata spxtregress" else 1e-10
            assert max(summary["max_abs"]) <= limit
        for exe in ("../release/kernel", "../reference"):
            line = subprocess.check_output([exe], cwd=path, text=True)
            np.testing.assert_allclose(
                np.fromstring(line.split(" ", 2)[2], sep=" "), ref, rtol=0, atol=1e-10
            )
        args = [
            "panel",
            "lag",
            "fe",
            "static",
            n,
            path / "edges.csv",
            str(path / "panel.csv") + "::y,x",
        ]
        fit = run(*args, 2000, "--se=joint:3")
        assert fit["observations"] == y.size and fit["balanced"]
        np.testing.assert_allclose(
            [*fit["coef"], fit["sigma2"]], baseline, rtol=0, atol=1e-10
        )
        beta, rho = fit["coef"]
        m = np.linalg.inv(np.eye(n) - rho * w)
        direct = beta * np.trace(m) / n
        total = beta / (1 - rho)
        np.testing.assert_allclose(
            fit["impacts"][0]["estimate"],
            [direct, total - direct, total],
            rtol=0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            fit["impacts"][0]["sd"], saved["impacts"][0]["sd"], rtol=0, atol=1e-10
        )
        y -= y.mean(axis=1, keepdims=True)
        x -= x.mean(axis=1, keepdims=True)
        z = w @ y
        e = y - beta * x - rho * z
        xx = (x * x).sum()
        rss = (e * e).sum()
        df = n * (t - 1)
        score = np.array([(x * e).sum(axis=0), (z * e).sum(axis=0)])
        grad = score.sum(axis=1)
        inputs = np.stack((x.ravel(), z.ravel()))
        info = (inputs @ inputs.T - 2 * np.outer(grad, grad) / rss) * df / rss
        info[1, 1] += (t - 1) * np.trace(w @ m @ w @ m)
        bread = np.linalg.inv(info)
        np.testing.assert_allclose(fit["covariance"], bread.ravel(), rtol=0, atol=1e-10)
        efficient = (score - np.outer(grad, (e * e).sum(axis=0) / rss)) * df / rss
        joint = bread @ efficient

        def hac(series):
            v = series @ series.T
            for j in range(1, 4):
                v += (1 - j / 4) * (
                    series[:, j:] @ series[:, :-j].T + series[:, :-j] @ series[:, j:].T
                )
            return v

        np.testing.assert_allclose(
            fit["robust"]["covariance"], hac(joint).ravel(), rtol=0, atol=1e-10
        )
        if name != "states":
            continue
        u = x * e / xx
        h = x * x / xx
        cluster = u.sum(axis=1)
        lev = h.sum(axis=1)
        expected = {
            "hc0": (u * u).sum(),
            "hc1": (u * u).sum() * y.size / (df - 1),
            "hc2": (u * u / (1 - h - 1 / t)).sum(),
            "hc3": (u * u / (1 - h - 1 / t) ** 2).sum(),
            "crv1": cluster @ cluster * n / (n - 1) * (y.size - 1) / (df - 1),
            "crv2": (cluster**2 / (1 - lev)).sum(),
            "crv3": ((cluster / (1 - lev)) ** 2).sum() * (n - 1) / n,
            "hac:3": hac(u.sum(axis=0, keepdims=True))[0, 0],
        }
        for method, var in expected.items():
            robust = run(*args, "--se=" + method)["robust"]
            assert not robust["joint"]
            np.testing.assert_allclose(robust["se"], [np.sqrt(var)], rtol=0, atol=1e-10)
        wild = run(*args, "--se=wild:999")
        assert wild == run(*args, "--se=wild:999") and wild["robust"]["se"][0] > 0
        local = str(path / "local.csv") + "::east,north,log_output_per_worker,one"
        for mode, extra in [("mean", ",unemp_centered"), ("0.5", "")]:
            surface = run("local", 16, 40, mode, local + extra)
            assert surface["converged"]
            print(mode, surface["sweeps"], surface["bandwidths"])
    print("Empirical fits, inference and benchmark receipts verified")


if __name__ == "__main__":
    real_panels()
    with tempfile.TemporaryDirectory() as tmp:
        parity(Path(tmp))
    print("Dense panel, impacts and local checks passed")
