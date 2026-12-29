# scripts/: repository and cluster scripts

Run from the repo root. `.sh` and `.py` files here are part of the
[source identity](../train/README.md#source-identity) recorded in checkpoints.

| Script | What it does | Invoke |
|---|---|---|
| `check.sh` | Release build, C++ tests, oracle, [local pytest selection](../tests/README.md#run), two 2,000-round fuzz runs and `check_docs.py`. Use `--full` for all pytest files and 20,000 rounds per driver. Use `--pytest TEST_PATH[::CASE] ...` to build just the extension and run selected tests in one process. CI runs the full suite plus Linux sanitizers | `./scripts/check.sh [--full]` (`PYTEST_WORKERS` overrides the pytest worker count) |
| `check_docs.py` | Checks [names](../docs/README.md#document-names), Markdown links and anchors, report titles, index entries and order, evidence placement, links from the owning text and local paths in data. `--list-evidence` prints a TSV inventory to stdout and diagnostics to stderr. `--check-work` also checks [local links](../docs/README.md#local-evidence) | `python scripts/check_docs.py [--list-evidence] [--check-work]` |
| `readme_figures.py` | Rebuilds the historical banner, strength chart and self-play loop in English and Chinese, Day and Night, with text outlined so GitHub shows the real fonts. Needs `fonttools`, `uharfbuzz` and the font files listed in its docstring | `python scripts/readme_figures.py FONT_DIR docs/assets/archive` |
| `borel2_live.py` | Draw the Borel 2 README panels in English and Chinese from counters and verified 4,000-deal scores. Uses the original README typography and palette via `live_figures.py`, with additional outlines in `docs/assets/borel2-glyphs.json` shaped by `readme_figures.py` using the same fonts. A dashed line and hollow markers distinguish Lemma from solid Theorem points. Endpoint labels show the last measured scores. Historical traces come from the public live branch at `b410224`. | `python scripts/borel2_live.py PUBLIC.json OUT_DIR` |
| `live_figures.py` | Shared drawing code and historical Lemma and Theorem chart: `fetch` reads both runs from W&B, `render` draws the SVGs with the standard library only, from outlines stored in `docs/assets/live-glyphs.json`; `glyphs` rebuilds that file with the real fonts after a text change | `python scripts/live_figures.py render DATA.json docs/assets/live-glyphs.json OUT` |
| `eval_danlm.sh` | The standard DanLM evaluation of one checkpoint on the Mac GPU: greedy play, seed 2026111001, tribute fraction 0.5, 4,000 deals unless `--deals` says otherwise. Our tribute follows the checkpoint's own marker (the fixed rule for every model so far). Never replaces an existing output. Warns when the checkpoint's recorded engine differs from the one evaluating it, so every checkpoint from before the November 29, 2026 legal-play change warns: its score is not comparable with scores measured under its own rules | `scripts/eval_danlm.sh CHECKPOINT OUTPUT [--deals N]` (`DANLM_ROOT`: default `.work/external/DanLM`) |
| `average_checkpoints.py` | Average trusted full or slim Borel checkpoints for evaluation. Replace explicit paths and weights with `--auto-recent 3 --live-dir LIVE --weight-scheme linear` for the three latest `u<update>/policy.pt` files with relative weights 1, 2, 3. The default is uniform. [Evaluation commands](../eval/README.md#model-soup). Requires matching engine, token schema, architecture and lineage. Only `--allow-mixed-lineage` relaxes lineage. The last input supplies config and progress. Includes the critic when all inputs have one, unless `--no-include-critic`. Writes a new file and a `.soup.json` receipt with normalized weights. Use the Borel 3 actor loader for that family. | `python scripts/average_checkpoints.py a.pt b.pt --weights 1 2 --output soup.pt` |
| `make_slim.py` | Keeps the actor and critic for evaluation, drops the stored opponents and empties the optimizer and RNG entries. Verifies the acting weights on readback before publishing the copy and its `.slim.json` record. Neither file may already exist. Keep the full file for resuming | `python scripts/make_slim.py FULL.pt SLIM.pt` |
| `borel2_off_equivalence.py` | Checks that a tree with every Borel 2 switch off trains bit for bit like another tree (for example the commit before the change): `dump` trains three small configurations (`tiny`; `live_like`, the live recipe's auxiliary heads, caches, router and snapshot population in miniature; `live_full`, which adds round summaries, the private trunk and the 15-rank frontend) single-threaded with deterministic algorithms and pickles initial weights, rollouts, losses, RNG states and updated weights; `compare` lists every difference except wall-clock and source-identity fields and exits 1 on any. `--device cuda` and `--set KEY=JSON` cover the GPU paths | `PYTHONPATH=OLD/python:OLD/oracle:OLD python scripts/borel2_off_equivalence.py dump OLD.pkl --run-dir RUNS_OLD`, the same on this tree, then `python scripts/borel2_off_equivalence.py compare OLD.pkl NEW.pkl` |

`eval_danlm.sh` also accepts a Borel `.actor.pt` exported by
[`python -m eval.export_actor`](../eval/README.md#inference-and-result-files).

`check.sh` and `eval_danlm.sh` take their interpreter from `PY` if set, then an active
`VIRTUAL_ENV`, then `.venv` if one exists (this checkout has none), then
`.work/external/danlm-venv`. A relative `PY` (and `DANLM_ROOT`) is resolved from the
caller's directory; a bare name such as `python3` is looked up on `PATH`. Run the Python
scripts here with that same interpreter.

The Borel 1 force-push publisher and rental watchdog are retired. Revision
`62ea0a3` preserves their source for inspection only. Do not run them against
live resources. The current publisher uses a dedicated checkout and normal
fast-forward updates. See [the handoff guide](../docs/TRAINING.md#formal-run-handoff).

## velocity/

Helpers that SLURM job scripts use to run from node-local memory (`/dev/shm`) instead of
network storage. Tested by `tests/test_velocity_scripts.py` (Linux only). Operating
guide: [docs/TRAINING.md](../docs/TRAINING.md).

The shared exit hook for staged runs stops the periodic writer and copies
both logs and checkpoints. If either pass fails, an otherwise successful job
exits 4. An earlier trainer error keeps its exit code. Persistent periodic
failure still exits 4 even if the final copy succeeds.

The Borel 2 wrapper keeps its own final copy, retry and verification. A GPU
sampler that ignores TERM gets two seconds to exit before a forced stop.
The Borel 2 monitor reads trainer output on one background thread. Its main
thread checks for pending stop signals even while the trainer is silent.
A graceful stop still requires the trainer to save a complete checkpoint
and the wrapper to verify the copy.

When resuming `train.history_ppo` or `train.history_ddp`, the saved recipe
wins except for `--updates` and allowed `--resume-set` changes. For example,
use `--resume-set num_envs=64` to run 64 tables per rank. A conflicting
ordinary flag such as `--num-envs 64` prints a warning with the effective
value on stderr once, on rank zero. Confirm the settings in `manifest.json`.

| File | What it does | Invoke |
|---|---|---|
| `velocity/gz_job_env.sh` | Single entry point for a job: staged Python, source and run directory, periodic sync, guards | `source` it after setting `GZ` (and `RUN` for training); inputs and outputs are in its header |
| `velocity/gz_job_lib.sh` | Functions shared by `gz_job_env.sh` and `build_shm_env.sh`. GPU detection retries an empty allocation twice, sleeping only between attempts | sourced only |
| `velocity/borel2_audit.py` | Check local handoffs, TF32 switches and MPS, eight-rank settings, learner rows, snapshot participation, curve points and protected updates offline. See the [u16824 handoff](../docs/TRAINING.md#formal-run-handoff) for the independent recovery review digest | `python -m scripts.velocity.borel2_audit RUN_DIRECTORY [--sync-review-sha256 SHA256]` |
| `velocity/borel2_stage.py` | Package a clean Borel 2 revision and the Slurm entry point, with checksums | `python -m scripts.velocity.borel2_stage NEW_DIRECTORY` |
| `velocity/borel2.sh` | One finite L40S allocation with health checks, local staging, a live MPS probe for shared cards and a verified final copy | Submit from the staged directory with optional `--preset l40s`. See [the operating guide](../docs/TRAINING.md#borel-2-on-velocity) |
| `velocity/borel2_run.py` | Check the full training recipe, validate a resume and record trainer wall time | Called by `borel2.sh`. Use `--check-only` locally. After a four-match recovery, keep `--resume-four-matches` on every resume (eight matches per step, no cross-batch balancing). Use `--preset l40s` for IEEE FP32 or `--preset l40s-tf32` for TF32, with 1, 2 or 4 ranks on one card and 2, 4 or 8 on two. |
| `velocity/borel2_verify.py` | Compare both checkpoint trees after final sync and atomically publish `verified.sha256` only on a complete match | `borel2.sh` uses one reader by default. Pass `--parallel-verify` to the wrapper for up to four simultaneous reads within the allocated CPU count. |
| `velocity/build_shm_env.sh` | Builds the node-local environment or source tree | `build_shm_env.sh env` or `build_shm_env.sh src ARCHIVE\|DIR NAME` |
| `velocity/shm_stage.sh` | Compatibility name for older kits; sources `gz_job_env.sh` | sourced only |
| `velocity/dynamic_gpu.py` | Dynamic 1/2/3-GPU SLURM planner (`layout`, `plan-next`, `check-upgrade`, `adjust-queue`). Without `--current-job`, `plan-next` uses node resources alone | called by `train-auto.sbatch` and login-node cron |
| `velocity/requirements-velocity.txt` | Pinned package set of the cluster environment | read by `build_shm_env.sh` |

New kits resolve the Python environment with `build_shm_env.sh env --print-path`.
The default cache key includes the managed Python binary, version, ABI,
requirements, Torch index and import guard. Choose a new directory for an
explicit `GZ_SHM_ENV` when its identity changes. Frozen kits keep their existing environment.

The final checkpoint check inventories both trees before and after hashing.
If an entry disappears during either scan, verification fails. Finish copying
files and stop writers before running the verifier again.
