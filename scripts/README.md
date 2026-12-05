# scripts/: repository and cluster scripts

Run from the repo root. `.sh` and `.py` files here are part of the
[source identity](../train/README.md#source-identity) recorded in checkpoints.

| Script | What it does | Invoke |
|---|---|---|
| `check.sh` | Release build, C++ tests, oracle, pytest, three fuzz runs, `check_docs.py`. CI runs the same checks and adds `preflight.sh` and Linux sanitizers | `./scripts/check.sh` (`PYTEST_WORKERS` sets parallelism) |
| `preflight.sh` | **Legacy DMC** smoke used by CI: two updates, then resume to four, with `train.dmc`. Says nothing about the Transformer trainer | `./scripts/preflight.sh [cpu\|cuda] [RUN_DIR]` |
| `check_docs.py` | Checks Markdown links and heading anchors, that every report is indexed once, that report data files sit under `docs/reports/data/`, and that no absolute home-directory path or local-file URL appears | `python scripts/check_docs.py` |
| `readme_progress_chart.py` | Draws the README strength chart from numbers in the script. It takes the output path as its only argument and parses no flags (`--help` would be used as a file name) | `python scripts/readme_progress_chart.py OUT.svg` |
| `eval_danlm.sh` | The standard DanLM evaluation of one checkpoint on the Mac GPU: greedy play, seed 2026111001, tribute fraction 0.5, 4,000 deals unless `--deals` says otherwise. Our tribute follows the checkpoint's own marker (the fixed rule for every model so far). Never replaces an existing output. Warns when the checkpoint's recorded engine differs from the one evaluating it, so every checkpoint from before the November 29, 2026 legal-play change warns: its score is not comparable with scores measured under its own rules | `scripts/eval_danlm.sh CHECKPOINT OUTPUT [--deals N]` (`DANLM_ROOT`: default `.work/external/DanLM`) |
| `make_slim.py` | Copies a training checkpoint without the stored opponents (`population`), for evaluation. Refuses to replace a file, checks that the policy identity is unchanged, and writes a `.slim.json` record beside the copy. Keep the full file for resuming | `python scripts/make_slim.py FULL.pt SLIM.pt` |

The three shell scripts above take their interpreter from `PY` if set, then an active
`VIRTUAL_ENV`, then `.venv` if one exists (this checkout has none), then
`.work/external/danlm-venv`. A relative `PY` (and `DANLM_ROOT`) is resolved from the
caller's directory; a bare name such as `python3` is looked up on `PATH`. Run the Python
scripts here with that same interpreter.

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
| `velocity/dynamic_gpu.py` | Dynamic 1/2/3-GPU SLURM planner (`layout`, `plan-next`, `check-upgrade`, `adjust-queue`); stdlib only | called by `train-auto.sbatch` and login-node cron |
| `velocity/requirements-velocity.txt` | Pinned package set of the cluster environment | read by `build_shm_env.sh` |
