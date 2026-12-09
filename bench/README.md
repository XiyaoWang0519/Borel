# bench/: speed measurements

All of these are diagnostic tools; none trains a lineage. Run Python tools from the repo
root as `PYTHONPATH=python:oracle:. python -m bench.<name> --help`. A CPU result says
nothing about GPU speed. Topic page: [docs/topics/speed.md](../docs/topics/speed.md).
Files here are part of the [source identity](../train/README.md#source-identity).

| File | Measures | Invoke |
|---|---|---|
| `bench_engine.cpp` | Rules engine decisions per second and candidate counts under random play | CMake with `-DGD_BUILD_BENCH=ON`, then `./build/bench/gd_bench [--seconds S] [--threads N]` |
| `CMakeLists.txt` | Builds `gd_bench` | included by the root build |
| `history_arms.py` | In-run speed A/B of options a resume may change; resumes a checkpoint into a scratch directory and saves nothing | `--resume CKPT --output DIR --arm NAME=KEY=VALUE,...` (repeat `--arm`) |
| `history_input_indexing.py` | Host time of the collector's `input_indexing` phase (`_plan`) with a SHA-256 fingerprint of every array it uploads, to compare two trees for bitwise-identical inputs | `[--envs N] [--identities K] [--output F]` |
| `history_steady_breakdown.py` | Learner forward/backward split by submodule (stream encoder, private decoder, candidate router, action tower, critic) on real minibatches after advancing to a long-history steady state (`--target-prefix`, default 550) | `--checkpoint CKPT \| --fresh [--device D] [--num-envs N] [--output F]` |
| `training_revision.py` | Whole PPO updates across two source checkouts; `--verify` records exact trajectory and state fingerprints instead of timings | `--output DIR [--case dense\|paged\|snapshots] [--verify]` |

One-off tools whose results are in reports (`candidate_router`, `history_gradients`,
`history_page_pool`, `history_public_events`, `history_stack`, `round_summary_probe`,
`tf32_check`) were removed on December 9, 2026; restore one from commit `d18381a` if needed.
