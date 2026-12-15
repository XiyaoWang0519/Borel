# bench/: speed measurements

All of these are diagnostic tools; none trains a lineage. Run Python tools from the repo
root as `PYTHONPATH=python:oracle:. python -m bench.<name> --help`. A CPU result says
nothing about GPU speed. Topic page: [docs/topics/speed.md](../docs/topics/speed.en.md).
Files here are part of the [source identity](../train/README.md#source-identity).

| File | Measures | Invoke |
|---|---|---|
| `bench_engine.cpp` | Rules engine decisions per second and candidate counts under random play | CMake with `-DGD_BUILD_BENCH=ON`, then `./build/bench/gd_bench [--seconds S] [--threads N]` |
| `CMakeLists.txt` | Builds `gd_bench` | included by the root build |
| `history_arms.py` | Compare options in one scratch run. Writes per-update metrics and summaries without saving weights | `--resume CKPT --output DIR --arm NAME=KEY=VALUE,...` (repeat `--arm`) |
| `history_dispatch.py` | CPU ATen operation counts and fingerprints for mixed-policy collection and a PPO minibatch | `python -m bench.history_dispatch` |
| `history_input_indexing.py` | Host time of the collector's `input_indexing` phase (`_plan`) with a SHA-256 fingerprint of every array it uploads, to compare two trees for bitwise-identical inputs | `[--envs N] [--identities K] [--output F]` |
| `history_steady_breakdown.py` | Learner forward/backward split by submodule (stream encoder, private decoder, candidate router, action tower, critic) on real minibatches after advancing to a long-history steady state (`--target-prefix`, default 550) | `--checkpoint CKPT \| --fresh [--device D] [--num-envs N] [--output F]` |
| `training_revision.py` | Whole PPO updates across two source checkouts; `--verify` records exact trajectory and state fingerprints instead of timings | `--output DIR [--case dense\|paged\|snapshots] [--verify]` |

One-off tools whose results are in reports (`candidate_router`, `history_gradients`,
`history_page_pool`, `history_public_events`, `history_stack`, `round_summary_probe`,
`tf32_check`) were removed on December 9, 2026; restore one from commit `d18381a` if needed.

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
