"""Sequential same-host fresh processes. Keep all samples, including cold starts."""

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from prepare import prepare

BASE = Path(__file__).resolve().parent
STATA = os.environ.get(
    "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
)
COMMANDS = {
    "Rust": ["../release/kernel"],
    "Clang": ["../reference"],
    "Python": [sys.executable, BASE / "bench_python.py"],
    "R": ["Rscript", "--vanilla", BASE / "bench_r.R"],
    "Stata Mata": [STATA, "-b", "do", BASE / "bench_mata.do"],
    "Stata spxtregress": [STATA, "-b", "do", BASE / "bench_stata.do"],
}


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample(path, engine):
    cmd = COMMANDS[engine]
    log = path / (Path(cmd[-1]).stem + ".log") if engine.startswith("Stata") else None
    if log:
        log.unlink(missing_ok=True)
    start = time.perf_counter_ns()
    text = subprocess.check_output(cmd, cwd=path, text=True)
    wall = (time.perf_counter_ns() - start) * 1e-9
    if log:
        text = log.read_text()
        version = next(s for s in text.splitlines() if s.startswith("ENGINE "))
        assert "SE=1" in version
        versions["Stata"] = version[7:]
    (line,) = [s for s in text.splitlines() if s.startswith("RESULT ")]
    seconds, *v = map(float, line.split()[1:])
    assert 0 < seconds < wall and len(v) == 3 and np.isfinite(v).all()
    return {"compute_s": seconds, "wall_s": wall, "estimate": v}


def summarize(samples, ref):
    diffs = np.abs(np.array([s["estimate"] for s in samples]) - ref)
    return {
        "samples": samples,
        "compute_s": statistics.median(s["compute_s"] for s in samples),
        "wall_s": statistics.median(s["wall_s"] for s in samples),
        "max_abs": diffs.max(axis=0).tolist(),
    }


def table(results):
    lines = [
        "| Panel | Engine | Compute ms | Wall ms | Compute / Rust | Max abs diff |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, case in results["cases"].items():
        rust = case["engines"]["Rust"]["compute_s"]
        for engine, d in case["engines"].items():
            lines.append(
                f"| {name} | {engine} | {1000 * d['compute_s']:.6f} | {1000 * d['wall_s']:.3f} | {d['compute_s'] / rust:.2f}× | {max(d['max_abs']):.3e} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    flags = ["-std=c11", "-Wall", "-Wextra", "-Werror", "-O3", "-mcpu=native"]
    os.environ.update(
        RAYON_NUM_THREADS="4",
        RUSTFLAGS="-C target-cpu=native",
        CARGO_TARGET_DIR=str(Path("target").resolve()),
    )
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"
    subprocess.run(["cargo", "build", "--release", "--locked"], check=True)
    subprocess.run(
        ["clang", *flags, "benchmarks/reference.c", "-o", "target/reference"],
        check=True,
    )
    versions = {
        "Rust": output("rustc", "-V"),
        "Clang": output("clang", "--version").splitlines()[0],
        "R": output("Rscript", "--version"),
        "Python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    results = {
        "utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "hardware": {
            k: output("sysctl", "-n", k)
            for k in ["machdep.cpu.brand_string", "hw.memsize", "hw.ncpu"]
        },
        "versions": versions,
        "clang_flags": flags,
        "rustflags": os.environ["RUSTFLAGS"],
        "sha256": {str(p): digest(p) for p in sorted(Path("data").glob("*.csv*"))},
        "columns": ["beta", "rho", "sigma2"],
        "runs": 9,
        "statistic": "median",
        "timing": "Fresh processes, graph setup outside score kernel. Native fits use 1 task on states and 4 on industry (Rayon and libdispatch pools initialized before timing). Numerical libraries limited to one thread. Mata states timer divided by 200 fits. spxtregress includes inference.",
        "cases": {},
    }
    for name in ["states", "industry"]:
        y, x, w = prepare(name)
        path = Path("target") / name
        engines = list(COMMANDS)
        if name == "industry":
            engines.remove("Stata spxtregress")
        runs = {e: [] for e in engines}
        for i in range(results["runs"]):
            j = i % len(engines)
            for engine in engines[j:] + engines[:j]:
                runs[engine].append(sample(path, engine))
            print(name, i + 1, flush=True)
        ref = runs["Rust"][0]["estimate"]
        fit = json.loads(
            output(
                "target/release/sppanel",
                "panel",
                "lag",
                "fe",
                "static",
                str(len(w)),
                path / "edges.csv",
                str(path / "panel.csv") + "::y,x",
                "2000",
                "--se=joint:3",
            )
        )
        np.testing.assert_allclose(
            ref, [*fit["coef"], fit["sigma2"]], rtol=0, atol=1e-10
        )
        results["cases"][name] = {
            "units": len(w),
            "periods": y.shape[1],
            "rows": y.size,
            "input_sha256": digest(path / "panel.bin"),
            "fit": fit,
            "engines": {e: summarize(samples, ref) for e, samples in runs.items()},
        }
    (BASE / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(table(results))
