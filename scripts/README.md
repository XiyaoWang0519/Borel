# scripts/: repository and cluster scripts

Run from the repo root. `.sh` and `.py` files here are part of the
[source identity](../train/README.md#source-identity) recorded in checkpoints.

| Script | What it does | Invoke |
|---|---|---|
| `check.sh` | Release build, C++ tests, oracle, pytest, three fuzz runs. Not identical to CI, which also runs `preflight.sh` and Linux sanitizers and skips the styled fuzz run | `PY=python ./scripts/check.sh` (default `PY` is `.venv/bin/python`; `PYTEST_WORKERS` sets parallelism) |
| `preflight.sh` | **Legacy DMC** smoke used by CI: two updates, then resume to four, with `train.dmc`. Says nothing about the Transformer trainer | `./scripts/preflight.sh [cpu\|cuda] [RUN_DIR]` |
| `check_docs.py` | Checks Markdown links and heading anchors, that every report is indexed once, and that report data files sit under `docs/reports/data/` | `python scripts/check_docs.py` |
| `readme_progress_chart.py` | Draws the README strength chart from numbers in the script. It takes the output path as its only argument and parses no flags (`--help` would be used as a file name) | `python scripts/readme_progress_chart.py OUT.svg` |
| `eval_danlm.sh` | Helper for the DanLM evaluation | see the script header |

## velocity/

Helpers that SLURM job scripts use to run from node-local memory (`/dev/shm`) instead of
network storage. Tested by `tests/test_velocity_scripts.py` (Linux only). Operating
guide: [docs/TRAINING.md](../docs/TRAINING.md).

| File | What it does | Invoke |
|---|---|---|
| `velocity/gz_job_env.sh` | Single entry point for a job: staged Python, source and run directory, periodic sync, guards | `source` it after setting `GZ` (and `RUN` for training); inputs and outputs are in its header |
| `velocity/gz_job_lib.sh` | Functions shared by `gz_job_env.sh` and `build_shm_env.sh` | sourced only |
| `velocity/build_shm_env.sh` | Builds the node-local environment or source tree | `build_shm_env.sh env` or `build_shm_env.sh src ARCHIVE\|DIR NAME` |
| `velocity/shm_stage.sh` | Compatibility name for older kits; sources `gz_job_env.sh` | sourced only |
| `velocity/requirements-velocity.txt` | Pinned package set of the cluster environment | read by `build_shm_env.sh` |
