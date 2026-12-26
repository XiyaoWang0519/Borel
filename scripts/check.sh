#!/usr/bin/env sh
# A small local check by default. --full runs the CPU suite and both long
# fuzz runs. CI also runs Linux sanitizers.
set -eu
if [ "$#" -eq 0 ]; then
  mode=local
  workers=2
  pytest_workers=$workers
  rounds=2000
  # Real deals, private-hand isolation, a PPO update, interrupted saves,
  # Borel 2 training and resume, and the exported player. Keep independent
  # entry points (benchmarks, distributed launchers, packaging) in --full.
  set -- \
    tests/test_rules_crosscheck.py tests/test_movegen_crosscheck.py \
    tests/test_flow_scenarios.py tests/test_engine_invariants.py \
    tests/test_simultaneous_tribute.py tests/test_encoder_golden.py \
    tests/test_bots.py tests/test_training_env.py tests/test_vecenv_smoke.py \
    tests/test_engine_digest.py tests/test_public_history.py \
    tests/test_history_config.py tests/test_history_model.py tests/test_history_decoder.py \
    tests/test_history_rollout.py tests/test_advantages.py tests/test_history_ppo.py \
    tests/test_history_population_filter.py tests/test_history_candidate_router.py \
    tests/test_history_candidate_router_integration.py tests/test_history_paged_cache.py \
    tests/test_history_round_summary.py::test_a_decision_reads_only_its_own_past \
    tests/test_history_round_summary.py::test_caches_reproduce_the_reference_over_six_rounds \
    tests/test_history_critic_rank.py::test_rank_critic_features_lossless_and_actor_blind_to_hidden \
    tests/test_history_borel2_heads.py::test_policy_ignores_the_hidden_hands_the_labels_read \
    tests/test_history_grid.py tests/test_borel2_off_equivalence.py \
    tests/test_history_eval.py::test_batched_history_play_equals_scalar_history_play \
    tests/test_botzone.py::test_numpy_actor_matches_torch \
    tests/test_actor_artifact.py tests/test_evaluation.py tests/test_paired.py \
    tests/test_search.py tests/test_play_support.py
elif [ "$#" -eq 1 ] && [ "$1" = --full ]; then
  mode=full
  workers=4
  # Preserve the Mac's higher pytest parallelism for explicit full runs.
  pytest_workers=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo "$workers")
  [ "$pytest_workers" -gt 8 ] && pytest_workers=8
  [ "$pytest_workers" -lt 2 ] && pytest_workers=2
  rounds=20000
  set -- tests
elif [ "$#" -ge 2 ] && [ "$1" = --pytest ]; then
  mode=pytest
  workers=2
  pytest_workers=0
  shift
else
  echo "Usage: $0 [--full | --pytest TEST_PATH[::CASE] ...]" >&2
  exit 2
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# A relative PY is relative to the caller; a bare name is left for PATH lookup.
case "${PY:-}" in /*) ;; */*) PY="$PWD/$PY" ;; esac
cd "$ROOT"
if [ "$mode" = pytest ] && [ ! -e "${1%%::*}" ]; then
  echo "Pass a test path relative to the checkout before pytest options: $1" >&2
  exit 2
fi
if [ "${PY+x}" = x ]; then
  :
elif [ -n "${VIRTUAL_ENV:-}" ]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
elif [ -x .work/external/danlm-venv/bin/python ]; then
  PY=.work/external/danlm-venv/bin/python
elif [ -f .git ] && common=$(git rev-parse --git-common-dir 2>/dev/null) &&
     [ -x "$common/../.work/external/danlm-venv/bin/python" ]; then
  # Share only the interpreter. Build the extension inside this worktree.
  PY="$common/../.work/external/danlm-venv/bin/python"
else
  echo "Set PY, activate VIRTUAL_ENV, or provide .venv/bin/python or .work/external/danlm-venv/bin/python" >&2
  exit 1
fi
echo "Running $mode checks with $PY"
PY_EXECUTABLE=$("$PY" -c 'import sys; print(sys.executable)')

# CMake probes sysctl on Apple Silicon. When that probe is blocked, dropping
# "-arch arm64" makes Ninja rebuild every object on each environment switch.
arch=
if [ "$(uname -sm)" = "Darwin arm64" ]; then
  arch="-DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES:-arm64}"
fi
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  ${arch:+"$arch"} \
  -DPython_EXECUTABLE="$PY_EXECUTABLE" -DGD_BUILD_FUZZ=ON -DGD_BUILD_BENCH=ON >/dev/null
parallel=${CMAKE_BUILD_PARALLEL_LEVEL:-$workers}
if [ "$mode" = pytest ]; then
  cmake --build build --parallel "$parallel" --target _gd_core
else
  cmake --build build --parallel "$parallel"
  ./build/cpp/tests/gd_tests
  "$PY" oracle/test_gd_reference.py
fi
# Set PYTEST_WORKERS=0 to debug without xdist.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH="$ROOT/python:$ROOT/oracle:$ROOT" \
  "$PY" -m pytest -q "$@" -n "${PYTEST_WORKERS:-$pytest_workers}" --dist=worksteal
[ "$mode" != pytest ] || exit 0
./build/cpp/fuzz/gd_fuzz --rounds "$rounds" --threads "$workers" --deep-every 1
./build/cpp/fuzz/gd_fuzz --rounds "$rounds" --threads "$workers" --deep-every 1 --driver greedy
"$PY" scripts/check_docs.py
echo "$mode checks passed"
