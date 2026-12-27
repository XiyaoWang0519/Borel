# bench/: speed measurements

All of these are diagnostic tools; none trains a lineage. Run Python tools from the repo
root as `PYTHONPATH=python:oracle:. python -m bench.<name> --help`. A CPU result says
nothing about GPU speed. Topic page: [docs/topics/speed.md](../docs/topics/speed.md).
Files here are part of the [source identity](../train/README.md#source-identity).

The Borel 2 wall-time and trajectory comparisons share the implementation
switch list in [training configuration](../train/history_config.py). Both
default to IEEE FP32. For TF32 logs pass `--allow-tf32` to the wall-time tool
or to both trajectory subcommands. Every input must use the same precision.
For cross-tree runs keep `state_fingerprint.py` beside the two benchmark scripts. Both use the trajectory byte format.
Recompute both sides of a revision comparison if one report predates
`fingerprint_format: trajectory-v1`. The old harness is available at `62ea0a3`.

| File | Measures | Invoke |
|---|---|---|
| `borel3_speed.py` | Paired whole-round Borel 3 CUDA updates from identical in-memory starting states, including optional same-sample gradient checks | `--output FRESH.jsonl --tables 4 --updates 5 --arms reference fast16 fast64 tf32 --verify` |
| `borel2_wall.py` | Effective new training rows, decisions and GPU hours from complete, unprofiled IEEE or TF32 runs, with paired block intervals | `--single DIR` or repeated `--pair BASE CANDIDATE` |
| `borel2_schedule.py` | Finite Slurm segments with queuing, startup, recovery, periodic saves and optional storage budgets | [Slurm slice estimates](#slurm-slice-estimates) |
| `borel2_trajectory.py` | Deterministic validation of all seats, learner rows, parameters, optimizer states and full checkpoints | `record` with trainer arguments or `compare BASE CANDIDATE REPORT` |
| `bench_engine.cpp` | Rules engine decisions per second and candidate counts under random play | CMake with `-DGD_BUILD_BENCH=ON`, then `./build/bench/gd_bench [--seconds S] [--threads N]` |
| `CMakeLists.txt` | Builds `gd_bench` | included by the root build |
| `history_arms.py` | Compare options in one scratch run. Writes per-update metrics and summaries without saving weights | `--resume CKPT --output DIR --arm NAME=KEY=VALUE,...` (repeat `--arm`) |
| `history_dispatch.py` | CPU ATen operation counts and fingerprints for mixed-policy collection and a PPO minibatch | `python -m bench.history_dispatch` |
| `history_steady_breakdown.py` | Learner forward/backward split by submodule (stream encoder, private decoder, candidate router, action tower, critic) on real minibatches after advancing to a long-history steady state (`--target-prefix`, default 550) | `--checkpoint CKPT \| --fresh [--device D] [--num-envs N] [--output F]` |
| `training_revision.py` | Whole PPO updates across two source checkouts; `--verify` records exact trajectory and state fingerprints instead of timings | `--output DIR [--case dense\|paged\|snapshots] [--verify]` |

One-off tools whose results are in reports (`candidate_router`, `history_gradients`,
`history_page_pool`, `history_public_events`, `history_stack`, `round_summary_probe`,
`tf32_check`) were removed on December 9, 2026; restore one from commit `d18381a` if needed.

## Precision gate

From the repository root with a matching engine build and CUDA PyTorch
environment, use a fresh model or supply a full Borel 2 checkpoint.

```sh
export PYTHONPATH=python:oracle:.
python -m bench.precision_gate --model borel2 --output b2.json
python -m bench.precision_gate --checkpoint "$CKPT" --output b2-checkpoint.json
python -m bench.precision_gate --model borel3 --depth 4 --output b3.json
```

Each arm starts from the same weights, engine decisions and legal lists.
The script compares FP32, TF32, BF16, BF16 with tiled attention, then the
last mode with FP8 FFNs. Check the effective flags for fallback. The
synchronized times and peak allocated bytes cover one fixed PPO minibatch
through Adam with synthetic advantages and returns, excluding self-play,
auxiliary heads and distributed communication. Replay compares a greedy
actor call to the differentiable pass. Raw gradients are matched by name
and shape before clipping. The report lists the matched count and names
with no gradient on either side. A one-sided omission fails the comparison.
Cosine and relative L2 use FP64 dot products and differences on the CPU
outside timed steps. The stress check uses an independent
double-precision math SDPA reference for boolean and learned masks.
The diagnostic exits nonzero on a nonfinite result or excessive VJP error,
replay error, p99 TV or gradient drift. Thresholds are engineering defaults.
Flip rates are descriptive. A null non-tie rate means there were no reference
gaps of at least 0.001. CPU smoke checks can use `--device cpu --small
--rows 3 --steps 1 --warmup 0` and do not validate the GPU paths.

## Borel 3 paired GPU check

Use one CUDA device. `reference` and `fast16` use the same limits (16 rows,
4,096 moves and 4,096 history positions). `fast64` raises the row and history
limits to 64 and 8,192. `tf32` uses the fast64 settings with TF32 enabled.
Omit that arm on devices older than Ampere. All use the 64-position model,
full legal lists, random depth per play, two epochs and all auxiliary losses.

The benchmark rotates arm order and restores the same model, Adam state,
tables and RNGs before every arm of a step. The last arm determines the
start of the next step. State stays in process memory. CUDA synchronization,
collection and learning are timed. Reset, checks and result logging are
outside the interval. Exclude the first step per arm and divide total new
rows by total elapsed seconds. Compare trajectory digests before calling
the played sequences identical. `--verify` separately compares first-epoch
gradients on a shared second-round buffer, including the previous summaries.

For the learner comparison use `--arms fast64 learner --verify`. Both arms
use the same collector and batch limits. On TF32-capable cards use
`--arms learner tf32 learner_tf32 --verify` to include the two TF32 paths.
If any learner arm is selected, verification compares the previous fast64
learner against the new one in IEEE FP32, including critic predictions.
With TF32 selected the benchmark also checks a matrix product and records
gradient agreement between IEEE and TF32 on the same buffer. First-use
critic graph capture falls in warmup. This script never saves the model.

Use `--tables 32 --updates 5 --arms learner early` to isolate early exit
during collection with the fast learner on both sides. Use `learner_tf32
early_tf32` for the equivalent TF32 pair. Compare digests and `collect`
separately from full update time. `reasoning_rows` counts one row for
each executed two-layer cycle in the original self-play round. It excludes
the four base layers, continuation labels, move readout and learning.

## Comparing training options

For a Lemma checkpoint with the [two-GPU training layout](../docs/TRAINING.md#3-the-live-recipe),
start from an empty scratch directory and use the same job-local MPS setup as the
training job. Set `CKPT` to a full checkpoint from the same engine and `OUT` to the
scratch directory. The following example isolates a change in chunk size.

```sh
PYTHONPATH=python:oracle:. python -m bench.history_arms \
  --resume "$CKPT" --output "$OUT" --device cuda \
  --world-size 8 --spread-gpus --ddp-backend ipc \
  --warmup 25 --blocks 4 --block-updates 6 \
  --arm four=microbatch_matches=4,balance_candidates=false \
  --arm eight=microbatch_matches=8,balance_candidates=false
```

`--arm` also supports `microbatch_candidates`, `balance_candidates`,
`rollout_prefill_learner_cache`, `learner_cuda_graphs` and `rollout_joint_learner`.
Compare balancing with the same positive candidate target and enough matches per
microbatch for a full minibatch. `local_candidate_swaps` counts whole-match
exchanges on the reporting rank. To compare `rollout_grouped_router`, use a TF32 checkpoint
with merged snapshot policies and Triton candidate attention on a compatible GPU.
Each switch clears inference caches. Summaries exclude warmup,
the first update after each switch and profiled updates. Compare
`decisions_per_wall_second` and `samples_per_wall_second` in `summary.json`.
Check histories, microbatches and allocation retries in `arms.jsonl`. Memory peaks are
per rank. Use a device monitor for the total across ranks.

Set process-wide variables such as `GUANZERO_PINNED_UPLOAD` and NCCL transport settings
before launching. Compare those in separate launches with the same checkpoint, software
and GPU placement. The in-process benchmark advances one training trajectory across
arms. Use independent runs and paired games to measure playing strength.

## Deterministic Borel 2 validation

Use a separate short allocation, the checkpoint's original process layout
and a fresh output directory for each side. Set
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `NVIDIA_TF32_OVERRIDE=0` and
`PYTHONPATH=python:oracle:.` before starting Python. On each staged tree,
run the same copy of the script with the arguments you normally pass to the
trainer. Include `--world-size` only for the distributed launcher.

```sh
"$PY" "$AUDIT" record --device cuda --output "$BASE" --resume "$START" --updates "$STOP"
"$PY" "$AUDIT" record --device cuda --output "$OPT" --resume "$START" --updates "$STOP" \
    --allow-source-change --resume-set learner_reuse_labels=true
"$PY" "$AUDIT" compare "$BASE" "$OPT" comparison.json
```

For TF32 diagnostics unset `NVIDIA_TF32_OVERRIDE`, use a TF32 trainer configuration
on both sides and pass `record --allow-tf32` and `compare --allow-tf32`. This
permits the recorded mode without changing trainer settings, deterministic
algorithms or exact mismatch reporting. Old untagged rows are IEEE only.

Run the comparison from the new checkout with both runs available. The
recorder hashes all legal lists in order and every seat's selected actions
before storage. It records the sampled rows and training targets before
completed rounds are discarded. Parameters and Adam state are checked on each
rank after every update, against both rank zero and the paired control.
Checkpoint comparison includes RNGs and the retained
population, excluding wall time and implementation metadata. A mismatch exits
nonzero. These checks cover the observed path only. The recorder adds
synchronization and CPU copies. Never use its times as throughput evidence.

## Paired Borel 2 runs

Use fresh output directories for each process launch. Keep the same checkpoint,
devices, process layout, batch sizes, random streams and update limit within a
pair. Interleave conditions and reverse order at the next start. A launcher
must write `start.json` beside each rank-zero manifest before comparing runs.
Record the verified SHA-256 of the actual full input in `checkpoint_sha256` and
the allocated device names in `gpu_names` (one entry per physical GPU). Include
any additional fixed controls in this receipt. The tool requires identical
receipts within each pair. For an unpaired measurement, use `--single DIR`.

```sh
PYTHONPATH=python:oracle:. python -m bench.borel2_wall \
  --pair base-a candidate-a --pair base-b candidate-b \
  --warmup 25 --updates 52 --output paired.json
```

The elapsed interval starts at the last warmup metrics row. Thus a periodic
save after update N counts toward the interval for N+1. Log startup, the forced
final checkpoint, staging, sync and scheduler wait separately. Count each
global learner row once regardless of PPO epochs. Phase maxima can come from
different ranks, and summing rank memory peaks can overstate device usage.
Use external telemetry to verify the device peak. The paired interval samples
circular blocks of four consecutive updates within each observed start.
Draws run in small batches with the same seed order and paired updates. The
interval does not estimate variation over unseen checkpoints. Equality of selected
metrics is a regression signal only. Check actual weights and Adam state for
a claim of exact replay.

When pooling starts, keep each arm's source digest, input recipe, hardware
and implementation switches fixed. Seeds and update limits may differ between
starts. The report counts distinct starting checkpoint digests and calculates
both arms' aggregate rates from total work divided by total time. The
`process_totals` field includes warmup, launch and final save only when every
arm of every pair has a complete launcher receipt. Its value is null otherwise.
The paired intervals and projections use the timed windows in `timed_totals`.

An optional `segment.json` next to `start.json` records the launcher's
monotonic time from process start through final exit. Provide `source`
(training source SHA-256), `started_update` (last saved update), `stop`
(last completed update), `returncode`, `wall_s` and `marks` (one
`[update, seconds_since_launch]` pair per output row). A complete receipt adds
`whole_process` rates for all new rows including warmup and the forced final
save. Scheduler wait and staging outside that process still require separate
accounting. Cost and time projections use the same paired resamples as the
steady throughput ratio.

### Slurm slice estimates

`python -m bench.borel2_schedule RUN` reads the same complete receipts. Set
`--warmup` and `--updates` to the measurement window. Pass all six time
inputs in seconds. Use `--limit-s` for the allocation time limit and
`--reserve-s` for the unused margin. Use `--stage-s` for the time before
trainer launch and `--sync-s` for time after exit. Include the hardware
guard, staging, model verification and persistence where appropriate.
`--queue-s` is the expected wait and is charged only to calendar time.
`--save-s` is the incremental time for a **pair** of periodic checkpoint
files. Measure this with the same persistence path and pool size.

The projection keeps observed launch, warmup, final save and exit costs.
It removes the periodic cost from the sample window, then fits whole
updates and counts periodic saves at their actual positions in one slice.
The margin stays unused. Check the projection under a range of waits,
peak save costs and pool sizes. It is a scenario at the measured starting
phase. Future job availability and the time taken by any one game can vary.
The Python helper `break_even_wait(a, b)` reports the wait that makes
configuration A match B's calendar rate. Negative means A is slower even
with an immediate allocation. Different global batches require separate
quality validation.

Optionally pass `--checkpoint-mib` with a high estimate for **one** full
checkpoint, including its resident historical policies. The projection
keeps one latest file and one numbered file per periodic save. It budgets
one extra file on each filesystem for atomic replacement and one more on
the node when resuming. The retained size excludes the temporary files and
the staged input. Allow for growth of the population over the segment.

`--home-budget-gib` and `--node-budget-gib` can independently cap the
projected stop update. Use space set aside for checkpoint files after
allowing for previous segments, scripts, logs, the training processes
and other users. A node using a memory filesystem also needs enough RAM
in the allocation. The estimate reports the original time-only count and
recomputes paid time and throughput at the earlier boundary. It never
changes the checkpoint interval or touches the actual files. Set
`--sync-s` for the expected volume of data to transfer and verify.

## Historical input planning probe

For the [December 6 CPU comparison](../docs/reports/data/input-indexing-cpu-2026-12-06.json),
use revision `62ea0a3` with its own extension and
`PYTHONPATH=python:oracle:. python -m bench.history_input_indexing --output after.json`.
For current collection timings use `--profile-collection`. The snapshot slot
regression tests remain part of the suite.

## Same-seed optimizer and epoch comparisons

[speed_ab_suite.py](speed_ab_suite.py) starts each arm from the same seed.
It measures whole updates after warmup, excluding construction and checkpoint
writes. Each fresh directory receives a JSON receipt with per-rank rows,
mean available diagnostics, maximum allocated bytes and aggregate fresh
samples per wall hour. The baseline always runs first. Use at least two
warmup updates to fill short replay. Different policies can visit different
positions. These timings do not measure playing strength.

For a Borel 2 seat sampling comparison, use
`python -m bench.speed_ab_suite --model borel2 --device cuda --snapshot-sweep --warmup 10 --updates 30 --output sweep`.
Each arm freezes the initial actor before the first deal and uses probability
0.5, 0.25 or 0.2. The receipt reports wall seconds per update, mean collection
and learning seconds (slowest rank per phase), collected learner rows per
update and trainable samples per wall second across ranks. Snapshot seat share
counts new seat assignments during timing, excluding warmup, and is null if
no matches started. Short runs can retain many tables from warmup.

Shared flags apply to every arm including the baseline. An arm's own settings
take precedence. For example, use `--rollout-async-env --rollout-lanes 2
--amp-bf16 --arms muon` to compare optimizers with the same collection and
precision settings. Borel 2 also accepts Q-CV, snapshot auxiliary, adaptive
microbatch and shared snapshot options. Specify a positive
`--microbatch-candidates` for adaptive CPU runs. Shared snapshots need CUDA
IPC and multiple ranks on a GPU.

CPU smoke uses small networks. CUDA uses the full Borel 2 recipe with four
matches per microbatch and candidate balancing off, or the 64-position,
384-wide Borel 3 model. Borel 2 uses synchronized ranks. Borel 3 runs
independent paired seeds (base seed plus rank) under torchrun. All arms keep
full legal lists. Run only on approved compute with the repository Python paths.

```sh
python -m bench.speed_ab_suite --model borel2 --output smoke2 --warmup 0 --updates 1
torchrun --standalone --nproc-per-node=2 -m bench.speed_ab_suite --device cuda --model borel2 --ddp-backend ipc --output dual2 --warmup 3 --updates 10
python -m bench.speed_ab_suite --device cuda --model borel2 --tables 16 --output single2 --warmup 3 --updates 10
python -m bench.speed_ab_suite --device cuda --model borel3 --tables 4 --output single3 --warmup 3 --updates 10
```


## Learner fusion

Run `python -m bench.learner_fusion_bench --tiny` for the CPU smoke check.
For a GPU comparison use `--device cuda --version 2 --rows 128 --history 8
--fused-layer-norm --compile-learner`. Optional `--checkpoint PATH` loads a
Borel 2 training checkpoint with actor and critic. Use `--version 3` for
random Borel 3 weights. Add `--tf32` to allow TF32 on both sides.

This is an actor and critic forward/backward microbenchmark with full engine
actions and a fixed diagnostic loss. It excludes collection, optimizer steps,
auxiliary losses and compilation warmup. Process CPU, synchronized wall and
stream elapsed times are per iteration. Kernel time, CPU self time and launch
API counts come from a separate profiled iteration. Peak allocated bytes
include the resident model. Compare `total_gpu_kernels` and
`gpu_kernel_reduction` (fraction saved) from CUDA device events. The launch API
counts can overlap and must not be added to the device count. CPU has no GPU
reduction measurement.

The benchmark prints `thresholds`, per-metric `checks` and `parity_passed`
before exiting. Override individual limits with `--max-diff-tol`,
`--min-grad-cosine`, `--max-tv-mean`, `--max-grad-rel-l2` and `--tie-margin`.
See the [gate ledger](../docs/reports/gate-relaxations-2026-12-27.md) for both
sets of defaults. IEEE checks every first choice. TF32 checks flips where the
reference top two log probabilities differ by at least the margin. Forced
moves have no second choice. Maximum and 99.9th percentile errors include
critic values. `policy_p99` covers only policy log probabilities. Mean total
variation averages the probability distance over decisions.
With compilation enabled, two extra batches vary rows, history and legal lists
after timing. `graphs_by_shape` reports cumulative Dynamo graph counts.
`recompiles` counts recompile events after warmup, alongside separate warmup
and graph-break counts. Compare each switch on its own as well as both together.
