# bench/: speed measurements

All of these are diagnostic tools; none trains a lineage. Run Python tools from the repo
root as `PYTHONPATH=python:oracle:. python -m bench.<name> --help`. A CPU result says
nothing about GPU speed. Topic page: [docs/topics/speed.md](../docs/topics/speed.md).
Files here are part of the [source identity](../train/README.md#source-identity).

| File | Measures | Invoke |
|---|---|---|
| `bench_engine.cpp` | Rules engine decisions per second and candidate counts under random play | CMake with `-DGD_BUILD_BENCH=ON`, then `./build/bench/gd_bench [--seconds S] [--threads N]` |
| `CMakeLists.txt` | Builds `gd_bench` | included by the root build |
| `candidate_router.py` | Real-batch forward/backward speed and memory of `CandidateBoardRouter` (Option A and Loop), widened Critic, and unpadded vs padded snapshots | `[--checkpoint CKPT] [--device D] [--output F]` |
| `history_arms.py` | In-run speed A/B of options a resume may change; resumes a checkpoint into a scratch directory and saves nothing | `--resume CKPT --output DIR --arm NAME=KEY=VALUE,...` (repeat `--arm`) |
| `history_gradients.py` | Gradient clipping plus encoder gradient metrics, with a parity check | `--device cpu` |
| `history_page_pool.py` | Page reservation in the paged KV cache against a per-entry loop | `[--device D] [--output F]` |
| `history_public_events.py` | Scalar against batched draining and ingest of public events | `[--output F]` |
| `history_stack.py` | Dense, causal-SDPA and KV-cache history stacks; training-speed measurements need CUDA | `--output F [--device cuda] [--collect-only]` |
| `training_revision.py` | Whole PPO updates across two source checkouts; `--verify` records exact trajectory and state fingerprints instead of timings | `--output DIR [--case dense\|paged\|snapshots] [--verify]` |
