"""Construct both balanced panels in unit-major order and freeze the directed graphs."""

from pathlib import Path

import numpy as np
import pandas as pd


def prepare(name):
    if name == "states":
        d = pd.read_csv("data/Produc.csv")
        assert not d.duplicated(["state", "year"]).any()
        coords = np.radians(d.drop_duplicates("state")[["lon", "lat"]].values)
        lon, lat = coords.T
        xyz = np.array(
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        )
        # Orthographic projection about the normalized mean state direction.
        center = xyz.mean(axis=1)
        center /= np.linalg.norm(center)
        east = np.cross([0, 0, 1], center)
        east /= np.linalg.norm(east)
        north = np.cross(center, east)
        final = d.loc[d.year == d.year.max()]
        assert list(final.state) == list(d.state.unique())
        local = np.c_[
            east @ xyz,
            north @ xyz,
            np.log(final.gsp / final.emp),
            np.ones(len(final)),
            final.unemp - final.unemp.mean(),
        ]
        distance = 1 - xyz.T @ xyz
        y, x = [
            np.log(d.pivot(index="state", columns="year", values=c).values)
            for c in ["gsp", "emp"]
        ]
        assert list(d.state.unique()) == sorted(d.state.unique())
    else:
        assert name == "industry"
        d = pd.read_csv("data/ff49.csv.gz", index_col="date")
        assert d.index.is_monotonic_increasing and d.index.is_unique
        distance = 1 - d.loc[:20041231].corr().values
        y, x = [a.loc[20050101:].values.T for a in [d, d.shift()]]
    n, t = y.shape
    np.fill_diagonal(distance, np.inf)
    neighbors = np.sort(distance.argsort(kind="stable")[:, :4], axis=1)
    w = np.zeros((n, n))
    w[np.arange(n)[:, None], neighbors] = 0.25
    assert np.isfinite([y, x]).all()
    path = Path("target") / name
    path.mkdir(parents=True, exist_ok=True)
    if name == "states":
        np.savetxt(
            path / "local.csv",
            local,
            delimiter=",",
            header="east,north,log_output_per_worker,one,unemp_centered",
            comments="",
        )
    with open(path / "panel.bin", "wb") as f:
        for a in ([n, t], neighbors, y, x):
            np.asarray(a, dtype="<f8").tofile(f)
    np.savetxt(
        path / "edges.csv",
        np.c_[np.repeat(np.arange(n), 4), neighbors.ravel(), np.ones(n * 4)],
        fmt="%d",
        delimiter=",",
    )
    np.savetxt(
        path / "panel.csv",
        np.c_[y.T.ravel(), x.T.ravel()],
        header="y,x",
        comments="",
        delimiter=",",
    )
    np.savetxt(path / "w.csv", w, delimiter=",", fmt="%.2f")
    return y, x, w


if __name__ == "__main__":
    for name in ("states", "industry"):
        prepare(name)
