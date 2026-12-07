# tests/: test map

## Run

Build the extension first (see [AGENTS.md](../AGENTS.md)), then from the repo root:

```sh
PY=.work/external/danlm-venv/bin/python   # or any Python with the requirements and a
                                          # matching gd build
"$PY" -m pytest -q tests -n 4 --dist=worksteal
```

`pyproject.toml` (`pythonpath`) and `conftest.py` both put the repo root, `oracle/` and
`python/` on the path, so `PYTHONPATH` is not needed; `GD_PACKAGE_DIR` selects another
built `gd`. With no path argument pytest collects `tests` and `oracle` (`testpaths`).
`scripts/check.sh` runs `tests` with BLAS threads capped, plus the C++ tests, oracle,
fuzzer and `check_docs.py` ([scripts/](../scripts/README.md)).

## Skips

On an Apple Silicon Mac about 1,600 tests pass and about 430 skip (November 29, 2026).

| Skipped | Reason |
|---|---|
| About 400 | Needs CUDA, Triton or a second device |
| About 30 | Shell tests of `scripts/velocity/` need Linux with `rsync` and `flock` |
| 1 | OpenGuanDan jar/Java not available |

**A green CPU run says nothing about the CUDA paths** (GPU rollout, caches, graphs,
Triton kernels). Some further tests skip when DanLM, `onnxruntime` or a local checkpoint
is absent, so a fresh clone skips more.

## Layout

Test files are intentionally **not** moved into subfolders: cluster job launchers name
some of them by path (marked **§** below, as of the newest job scripts), and some tests
import helpers from other test modules. Fixtures are in `fixtures/`: `botzone_guandan_judge.py` (a Botzone
judge, independent of our referee), `ogd_trace_sample.jsonl` (an OpenGuanDan trace),
`v1t_reference.json.gz` (recorded outputs of the compiled V1T agent),
`danlm_pure_reference.json.gz` (the same for the compiled DanLM v1 agent).

## Map

All names are `tests/<name>`. "Legacy" = the earlier MLP players.
**‡** marks a file whose name misleads; the right column says what it really tests.

### Engine and rules (cross-checked against the oracle)

| Files | Covers |
|---|---|
| `test_rules_crosscheck.py`, `test_movegen_crosscheck.py` | Card readings and move generation against `oracle/gd_reference.py` |
| `test_flow_scenarios.py`, `test_engine_invariants.py` | Round-flow scenarios and invariants of `docs/RULES.md` |
| `test_encoder_golden.py` | Observation and action encodings |
| `test_bots.py`, `test_styled_bot.py` | In-engine greedy/random and styled bots |
| `test_vecenv_smoke.py`, `test_training_env.py` | Vectorized environment buffers, labels, logs |
| `test_env_styles.py` ‡ | Only `VecEnv.set_styles` while a batch is pending |

### Transformer model

| Files | Covers |
|---|---|
| `test_history_model.py`, `test_history_decoder.py`, `test_public_history.py` | Actor/critic contracts, private decoder, public tokens |
| `test_history_candidate_features.py` §, `test_history_negative_slope.py` § | Opt-in scorer inputs, leaky unit and norms (the patterns for a new option) |
| `test_history_candidate_router.py`, `test_history_candidate_router_integration.py` | `CandidateBoardRouter` core math, `segment_softmax_nd`, unpadded snapshots, random-`K` PPO parity, rejections and `loop=K:` eval |
| `test_history_aux.py`, `test_history_lead_head.py` §, `test_history_response.py`, `test_history_response_vectorized.py` | Auxiliary heads and their labels |
| `test_history_private_fusion.py`, `test_history_private_sdpa.py`, `test_history_qk_norm.py` | Private attention variants and its CUDA workaround |
| `test_history_sequence_decoder.py` | The decoder through caches, masking, PPO and evaluation together |
| `test_history_large_trunk.py` ‡ | The wider private decision path on CPU: CLI, checkpoint, rejected paths, 2-rank run |

### Training loop

| Files | Covers |
|---|---|
| `test_history_config.py`, `test_advantages.py` | Config and CLI; advantage estimation |
| `test_history_ppo.py`, `test_history_ddp.py`, `test_history_microbatch.py` | End-to-end update, resume, multi-rank, learner microbatch gradient accumulation |
| `test_history_shared_reduce.py` | `--ddp-backend ipc` group planning; on CUDA, 4 ranks agree bitwise with each other and with the host sum |
| `test_history_rollout.py`, `test_history_public_batch.py`, `test_history_batch_grouping.py` | Event store, prefixes, privacy, learner batches |
| `test_history_population.py`, `test_history_population_filter.py` | Snapshot opponents, archive, behaviour probe |
| `test_history_exploration.py`, `test_history_gradients.py`, `test_history_habit.py` | Exploration floor, gradient clipping, planted-habit diagnostic |
| `test_history_training_signal.py` ‡ | Training batches keep earlier rounds; rewards stop at round boundaries |

### Caches and speed paths

| Files | Covers |
|---|---|
| `test_history_inference.py`, `test_history_paged_cache.py` §, `test_history_triton_cache.py` | The three rollout KV caches |
| `test_history_cache.py` ‡ | The old offline reference cache (`belief_model`), not the production cache |
| `test_history_host_cache.py`, `test_history_host_rollout.py`, `test_history_preuploaded_lengths.py`, `test_history_transfers.py` | Host-side indexing and host/device copies |
| `test_history_prefill.py`, `test_history_frozen_collection.py`, `test_history_trim.py` | Learner cache prefill, frozen-weight scopes, CUDA cache trim |
| `test_history_snapshot_batch.py` §, `test_history_snapshot_layout.py`, `test_history_wide_projection.py`, `test_history_cached_sampling.py` | Merged opponent inference and sampling |
| `test_history_cuda_graphs.py`, `test_history_graph_intervals.py` | CUDA graph capture (CPU tests use fake handles) |
| `test_history_decision_graphs.py` | Buckets and validation of `--rollout-decision-graphs`; on CUDA, graph results against the eager forward in the trainer's collector |
| `test_history_learner_attention.py`, `test_history_learner_layout.py`, `test_history_length_groups.py` | Learner attention batching |
| `test_history_scorer_and_adam.py` | Factorized candidate scorer first layer, auxiliary zero-bridge cleanup, resumed Adam CPU steps |
| `test_history_round_summary.py` | Route A round summaries (`--round-summary-tokens`): default off, causality, seat equivariance, reference vs batched/paged/merged caches and collector over 4+ rounds, page recycling, gradients, training and resume, rejected consumers, DanLM round-0 slab cache, probe smoke |
| `test_history_snapshot_decoder_kv.py` | Snapshot seats' decoder K/V pages (`--rollout-snapshot-decoder-kv-cache`): cached against projected scoring for router and legacy scorers, pruning, invalidation, release, resume |
| `test_history_input_indexing.py` | Snapshot-head slot checks once per frozen collection: bitwise-identical collection, a weight change still fails it |
| `test_history_tf32.py` | `--tf32`: config, resume, checkpoint and manifest record, `NVIDIA_TF32_OVERRIDE` conflicts, the `bench.tf32_check` tool |
| `test_history_snapshot_offload.py` | Population snapshots on the CPU under fully merged snapshot inference: stacked slot growth in steps of 4 and per-tensor resize, cross-device slots, the cache device guard, identical Route A + router rollouts, fingerprints, checkpoints, schedule arms and trainer resume (cross-device cases on CUDA only); fault injection in the stacked copy's resize, shrink and slot write; CPU-first memory-mapped checkpoint loading and exact resume |
| `test_history_rank_encoder.py` | `--private-rank-layers` / `--candidate-rank-readout`: default off unchanged (init digests recorded at baed63f), lossless observation split at every level and mask, power order against the engine, candidate rank weights and the exact-zero pass addon, fail-closed scorer, scalar/cache/learner/merged and Route A parity, gradients, steering and DanLM arena callers, trainer save/slim/resume, refusals |
| `test_history_snapshot_greedy.py` | Snapshot seats playing their top candidate (`--snapshot-greedy`): both collector paths agree, the learner still samples, resume and manifest |
| `test_history_devices.py`, `test_history_collect_profile.py` | Split rollout/learner devices; profiling changes nothing |
| `test_paged_attention_integration.py` | Paged attention through the real cache and self-play (CUDA) |
| `test_paged_attention_prototype.py` ‡ | The **current** paged attention reference and kernel: CPU layout checks, CUDA parity |
| `test_history_arms_bench.py`, `test_training_revision.py`, `test_history_steady_breakdown.py` | The `bench/` tools |

### Evaluation

| Files | Covers |
|---|---|
| `test_evaluation.py`, `test_batched_evaluation.py` | Duplicate scoring, probes, scalar against batched |
| `test_history_eval.py`, `test_lineage_eval.py`, `test_paired.py`, `test_checkpoint_average.py` | History-aware evaluators, head to head, paired differences, averaging |
| `test_history_pilot.py` ‡ | The frozen evaluator (`eval.history_frozen`): input hashes and seat pairs. Not a training pilot |
| `test_search.py`, `test_history_entropy.py`, `test_private_attention_audit.py`, `test_record_games.py` | Search and diagnostics |
| `test_back_return_worlds.py`, `test_tribute_evaluation.py`, `test_crossplay.py` | Tribute and cross-play studies |
| `test_stage_b_baseline.py` ‡ | Fixed styled bots, the baseline CLI and a real DMC throughput run; no Stage B training |

### External opponents, Botzone and play

| Files | Covers |
|---|---|
| `test_danlm_bridge.py`, `test_danlm_platform.py`, `test_danlm_hand_cache.py`, `test_danlm_fast_obs.py`, `test_danlm_batched_arena.py` | DanLM adapters (the last two partly need DanLM) |
| `test_steering.py` | Steering directions and the DanLM style arena (the end-to-end test needs DanLM) |
| `test_danlm_pure.py` | DanLM v1 run by our own code against recorded decisions of the compiled agent (inputs anywhere; Q values, choices and the Linux arena need DanLM's weight file) |
| `test_v1t.py`, `test_ogd_adapter.py` | V1T player; OpenGuanDan adapter |
| `test_botzone.py`, `test_botzone_engine.py`, `test_botzone_fallback.py` | Botzone protocol, NumPy parity, Python rules against `gd`, fallbacks |
| `test_play_support.py` ‡ | Specific endgame and tribute readings at the training, web table and Botzone entry points |
| `test_wechat.py` | `play.wechat` visible-table controller: a transcript built from what a table shows gives the same actor input as the real deal (play and tribute), displayed holdings, wild straight flushes, disambiguation by the next public play |

### Legacy MLP and infrastructure

| Files | Covers |
|---|---|
| `test_training.py` ‡ | The legacy DMC trainer only |
| `test_stage_b_policy.py`, `test_model_fusion_split.py` | Legacy Stage B policy; MLP scoring |
| `test_candidate_union.py` ‡ | Legacy Stage B candidate pruning with one short PPO update |
| `test_belief_probe.py`, `test_belief_model.py`, `test_styled_collection.py` | Offline belief probes and round logs |
| `test_belief_collection.py` ‡ | One check of the old (schema 1) round-log file layout, read as raw arrays, not through the probe's loader |
| `test_engine_digest.py`, `test_cpu_budget.py`, `test_node_local.py`, `test_velocity_scripts.py`, `test_velocity_dynamic_gpu.py` | Engine digest, CPU planning, cluster staging guards, dynamic 1/2/3-GPU SLURM planner |
