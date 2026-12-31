#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONOPTIMIZE=0 RAYON_NUM_THREADS=4
export RUSTFLAGS="-C target-cpu=native"
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo build --locked --workspace --release
cargo test --locked --workspace --release
clang -std=c11 -Wall -Wextra -Werror -O3 -mcpu=native benchmarks/reference.c -o target/reference
if [[ -x "${SPPANEL_PYTHON:-/tmp/sota-venv/bin/python}" ]]; then
    "${SPPANEL_PYTHON:-/tmp/sota-venv/bin/python}" benchmarks/check.py
else
    uv run --no-project --python 3.12 --with numpy --with scipy --with pandas --with statsmodels python benchmarks/check.py
fi
shopt -s nullglob dotglob
workflows=(.github/workflows/*.{yml,yaml})
if (( ${#workflows[@]} )); then
    echo 'Hosted workflows are prohibited' >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.github/workflows/.*\.ya?ml|\.(status|prompt\.txt|runner\.sh|run\.log|events\.jsonl|last\.md)|.*\.(log|dta|DONE)|target/.*|__pycache__/.*)$'; then
    echo 'Forbidden tracked files' >&2
    exit 1
fi
git diff --check
git diff --cached --check
echo 'Local checks passed'
