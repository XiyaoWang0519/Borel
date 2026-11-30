#!/usr/bin/env sh
# Release build, C++/oracle/Python suites, three fuzz profiles and documentation.
# CI also runs legacy learner preflight and Linux sanitizers. Fails on first error.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# A relative PY is relative to the caller; a bare name is left for PATH lookup.
case "${PY:-}" in /*) ;; */*) PY="$PWD/$PY" ;; esac
cd "$ROOT"
if [ "${PY+x}" = x ]; then
  :
elif [ -n "${VIRTUAL_ENV:-}" ]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
elif [ -x .work/external/danlm-venv/bin/python ]; then
  PY=.work/external/danlm-venv/bin/python
else
  echo "Set PY, activate VIRTUAL_ENV, or provide .venv/bin/python or .work/external/danlm-venv/bin/python" >&2
  exit 1
fi
echo "Python: $PY"
PY_EXECUTABLE=$("$PY" -c 'import sys; print(sys.executable)')

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PY_EXECUTABLE" -DGD_BUILD_FUZZ=ON -DGD_BUILD_BENCH=ON >/dev/null
cmake --build build -j

./build/cpp/tests/gd_tests
"$PY" oracle/test_gd_reference.py
# Bound worker and BLAS thread counts: -n auto oversubscribes smaller hosts.
# Set 0 to debug.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH="$ROOT/python:$ROOT/oracle:$ROOT" \
  "$PY" -m pytest -q tests -n "${PYTEST_WORKERS:-4}" --dist=worksteal
./build/cpp/fuzz/gd_fuzz --rounds 20000 --threads 4 --deep-every 1
./build/cpp/fuzz/gd_fuzz --rounds 20000 --threads 4 --deep-every 1 --full
./build/cpp/fuzz/gd_fuzz --rounds 20000 --threads 4 --deep-every 1 --driver styled
"$PY" scripts/check_docs.py
echo "all checks passed"
