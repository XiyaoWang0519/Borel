# tests/: test map

[Run](#run) · [Shared fixtures](#layout) · [Rules](#engine-and-rules-cross-checked-against-the-oracle) · [Model](#transformer-model) · [Training](#training-loop) · [Performance](#caches-and-speed-paths) · [Evaluation](#evaluation) · [Opponents and play](#external-opponents-botzone-and-play) · [Infrastructure](#infrastructure)

## Run

Run from the repo root. The script builds the extension and caps BLAS threads.

```sh
./scripts/check.sh                       # local checks, two pytest workers
./scripts/check.sh --full                # optional, to reproduce the full suite locally
./scripts/check.sh --pytest tests/test_history_population.py  # targeted iteration
```

The `--pytest` command builds only this checkout's Python extension and runs
the named tests without parallel workers by default. Give a path or node ID
first, then any additional paths or pytest filters. A linked Git worktree can
use the primary checkout's environment even when its own `.work/` is empty.
An explicit `PY`, an activated environment and local environments take priority.

The local and full modes run all C++ unit tests, the independent Python oracle, both fuzz
drivers and the documentation check. The [local list](../scripts/check.sh)
covers rules and legal moves, privacy, history caches, training and resume,
Borel 2, export and play. It runs 2,000 rounds per fuzz driver.

Before a code commit, run the local checks plus the affected tests they miss.
Use the diff and the map below to choose additional files or individual cases.
Some files contribute only selected cases to the local checks. CI runs the full suite.

`--full` and CI discover all files under `tests/` and run 20,000 rounds per
driver. This includes the multi-process trainers, full cache comparisons,
benchmarks and packaging. The distributed and HTTP tests need loopback sockets.
New files enter the full suite automatically. Keep the local list small.

For the [Borel 3 CPU reference](../train/README.md#borel-3-reference), run
[`test_borel3.py`](test_borel3.py). It covers both layouts, the full-size
forward, ragged attention gradients, privacy, summaries, physical rank labels,
public count bounds, a small self-play update in each layout, checkpoint
restore with and without the count head and legacy path rejection. Planning
tests cover first-finisher cutoffs, missing targets, disagreement sampling,
fallback, isolation of the main trajectory and exact resume with planning enabled.
A clean Python process constructs the Borel 3 trainer and plays an evaluation
decision without importing the history actor, collector, trainer or snapshot runtime.
[`test_borel3_fast.py`](test_borel3_fast.py) checks the opt-in 64-position
batching path, causal reads, shared public gradients, projected history,
mixed-depth draws, per-cycle active rows, resume and the TF32 device guard.
It also compares the reference and fast gradients with move feedback and
planning targets enabled together.
The early-exit check compares every move score and the sampler state.
The CUDA-only critic
replay test checks changed parameters, gradient reset and incomplete chunks.
[`test_borel3_screening.py`](test_borel3_screening.py) checks the public
decision profile against hidden-hand reshuffles, true trick-holder parity in
round 0 and later rounds, bucket and gap ordering, probe ranking that keeps
uniform slots, profile attachment during collection, and an endgame-screened
fast update with feedback gradients and resume. It also checks resuming an
older checkpoint without the new flag.
[`test_borel3_critic_teacher.py`](test_borel3_critic_teacher.py) checks
1-ply forced-move advancement, exact terminal returns, seat-perspective sign
flips, KL-regularized target probabilities, fast/scalar parity, feedback
gradients, and backward-compatible resume for `--critic-distill-*`.
[`test_borel3_search.py`](test_borel3_search.py) checks Borel 3 deploy-bundle
export/reload (including `engine_digest` validation and `known`-card weights),
bit-exact hidden-hand invariance for `uniform`, `conditional` and
`allocation_rank` samplers, duplicate smoke runs, and zero legacy imports.

`pyproject.toml` (`pythonpath`) and `conftest.py` both put the repo root, `oracle/` and
`python/` on the path, so `PYTHONPATH` is not needed; `GD_PACKAGE_DIR` selects another
built `gd`. With no path argument pytest collects `tests` and `oracle` (`testpaths`).

## Skips

Use `pytest -rs` for the actual skip reasons on this host. Most skips on macOS
require CUDA, Triton, a second device or the Linux cluster scripts with `flock` and `rsync`.

**A green CPU run says nothing about the CUDA paths** (GPU rollout, caches, graphs,
Triton kernels). Some further tests skip when DanLM, `onnxruntime` or a local checkpoint
is absent, so a fresh clone skips more.

## Layout

Keep test modules at their existing paths. Cluster launchers name some files
directly (marked **§** below). A test must work when collected on its own.
Import shared fixtures and scenarios from `tests.support` or `tests.helpers`
instead of importing a `test_*.py` file. Pytest rewrites assertions in the
support package too.

Shared pieces, so a file does not copy them:

- `conftest.py` fixtures: `device` (CPU, and CUDA where available), `single_thread`,
  `deterministic`, `no_tf32`, and `exact_torch` (all three, for bitwise path comparisons).
  Apply a numerics fixture to a whole file with
  `pytestmark = pytest.mark.usefixtures("exact_torch")`.
- `helpers.py` (import as `tests.helpers`; not a test file): `DEVICES` and `CUDA` for
  `parametrize` and marks, `torch_mode` (the same settings as a context manager, for
  module-scoped fixtures), `assert_bits`, tiny models (`tiny_config`, `tiny_actor`,
  `small_trainer`), `danlm_arena_or_skip`, and the replay of recorded compiled-agent rounds
  shared by `test_v1t.py` and `test_danlm_pure.py`.

| Shared scenarios | Location |
|---|---|
| Engine steps, public streams, prefixes, response labels | [history](support/history.py), [rounds](support/rounds.py) |
| Small model settings, checkpoints, real positions and candidate lists | [models](support/models.py), [positions](support/positions.py) |
| Grid batches, three-round fixture, snapshot calls, collector comparisons | [grid](support/grid.py), [snapshots](support/snapshots.py), [comparison](support/comparison.py) |
| Blind table fixture, endgames, clean interpreter checks | [play](support/play.py), [isolated](support/isolated.py) |

Data fixtures are in `fixtures/`: `botzone_guandan_judge.py` (a Botzone
judge, independent of our referee), `ogd_trace_sample.jsonl` (an OpenGuanDan trace),
`v1t_reference.json.gz` (recorded outputs of the compiled V1T agent),
`danlm_pure_reference.json.gz` (the same for the compiled DanLM v1 agent).

### V1T reference checks

The reference player ran on macOS arm64. [test_v1t.py](test_v1t.py) checks
the state and legal actions exactly. Its separate score and choice checks
use the real int8 ONNX weights. On Linux x86-64, even the recorded inputs
can produce different scores and choices (also observed in `9016e87`).
To isolate a code change, replay the same deals on both revisions with
the same weights, CPU and ONNX Runtime version. Keep the original fixture
and tolerances for the cross-platform comparison.

`test_portable_int8_scores_match_both_cpus` separately checks the four complete
score arrays against SHA-256 digests measured on both CPUs with the arena's
`--portable` settings. A passing control leaves the original native test
unchanged. Run both with `V1T_ONNX` pointing to the recorded INT8 model and
onnxruntime 1.30.0 installed. See the [diagnostic replay](../docs/reports/data/recheck-2026-12-26/v1t/replay.py).

## Map

All names are `tests/<name>`.
**‡** marks a file whose name misleads; the right column says what it really tests.

### Engine and rules (cross-checked against the oracle)

| Files | Covers |
|---|---|
| `test_rules_crosscheck.py`, `test_movegen_crosscheck.py` | Card readings and move generation against `oracle/gd_reference.py` |
| `test_flow_scenarios.py`, `test_engine_invariants.py` | Round-flow scenarios and invariants of `docs/RULES.md` |
| `test_simultaneous_tribute.py` | Simultaneous double tribute and back-tribute (RULES.md 9.2, T-FLOW-14): hidden first choice, joint reveal, tribute-phase partner bit |
| `test_encoder_golden.py` | Observation and action encodings |
| `test_bots.py` | Greedy choices against legal moves, bomb conservation, random opponents and `is_legal` |
| `test_vecenv_smoke.py`, `test_training_env.py` | Vectorized environment buffers, legal action counts, labels and logs |

### Transformer model

| Files | Covers |
|---|---|
| `test_history_model.py`, `test_history_decoder.py`, `test_public_history.py` | Actor/critic contracts, private decoder, public tokens |
| `test_history_candidate_features.py` §, `test_history_negative_slope.py` § | Opt-in scorer inputs, leaky unit and norms (the patterns for a new option) |
| `test_history_candidate_router.py`, `test_history_candidate_router_integration.py` | `CandidateBoardRouter` core math, `segment_softmax_nd`, unpadded snapshots, PPO parity and resume, rejections |
| `test_history_aux.py`, `test_history_lead_head.py` §, `test_history_response.py` | Auxiliary heads and their labels |
| `test_history_branch.py` | Branch learning, read-only `VecEnv.row_state`, sampling quotas and candidate picks, collected points and replay labels, zero-weight equivalence, carried labels, empty batches, offloaded snapshots with Triton enabled, sparse-pair gradients across microbatches and ranks, DDP timing, resume and selection independent of hidden hands |
| `test_history_exploration.py` | Exploration schedule: stage and weights by hand, the trainer's weighted entropy against a hand computation, the PPO ratio independent of the weights, unit weights bit-identical to the global entropy (one thread), microbatches against the whole minibatch, relaxed tables from seed, window and table, solo tables and no extra draws at share 0, resume continuing the schedule, no new stored fields when off, refusals, two-rank DDP |
| `test_history_borel2_heads.py` | Card-count and can-beat heads: `can_beat_labels` against the oracle (wild cards, four jokers, straight flushes, one-play finish), count targets, bounds and baseline, candidate selection, heads off change nothing, privacy (hidden cards swapped keep the policy), length groups, microbatches, resume adding heads, two-rank DDP, label timing |
| `test_history_grid.py` | Borel 2 grid, seat reviews, cache and prefix parity, legal redeals, teaching gradients, inference export, Adam state when adding heads, teaching warmup across empty collections and resume, offline critic comparison |
| `test_history_grid_kernels.py` | Grid attention, shared review scores, seat and prefix isolation, backward launch limits, dense-reference output and gradient checks, and repeatability on CUDA |
| `test_history_grouped_graph.py` | Bounded CUDA replay, live candidate counts, interleaved short and regular graphs, five-rank gather and fallback, projection tiles, residuals and gates with remapped weights, private scratch, in-place slot writes and table resize |
| `test_history_full_hand_graph.py` | All suits, both wilds, all seats, hidden hand swaps and complete replies over multiple rounds, including combined Borel 2 graph replay, early hand reads, current-policy sampling and snapshot argmax |
| `test_history_rank_graph.py` | Compact hand-reader tiles, sparse slots, CUDA identity and weight isolation, padding, table invalidation and hand reads before the public cache lookup |
| `test_history_decoder_graph.py` | Private decoder projection packing, exact CUDA state parity, public page reuse, stream and weight changes, fallback |
| `test_history_append_graph.py` | Public event ordering, padding, exact CUDA page contents, pool growth and weight refresh |
| `test_history_summary_graph.py` | Public round summaries, slot grouping, length bounds, masked padding, and CUDA replay after slot writes |
| `test_history_grid_rollout.py` | Borel 2 merged snapshots and joint learner parity, paged grid K/V, and learner slot invalidation |
| `test_history_critic_rank.py` | 16-slot critic, `q_offline compare` with disjoint deals, GAE lambdas, variance, slope and Spearman rank correlation, calibration against realized team returns with GAE and VRPO, parameter count, lossless hidden-card features, privacy, train/resume/`make_slim.py`/`exploration_audit`, calibration totals across two ranks with nonempty samples |
| `test_history_vrpo.py` | VRPO / Q-boosting (`--vrpo`), offline policy expectations for sampled and greedy seats, config refusals, zero-init `Q == V`, reduction to GAE when Q is constant, hand-computed two-team sign flips, stored candidate probabilities across `next_iteration` and coexistence with branch learning, flat and structured Critic train/resume/`make_slim.py`, two-rank DDP with exact critic agreement against the final checkpoint |
| `test_borel2_speed_units.py` | FP32 equivalence of learner operations |
| `test_borel2_bench.py` | CPU benchmark output with both measured and profiled learner steps, backward dispatch and trace checks |
| `test_borel2_off_state.py` | Initial weights, precision, pool lineage and metric filters in the all-off comparison |
| `test_borel2_off_equivalence.py` | `scripts/borel2_off_equivalence.py`: two dumps of the same tree agree, a changed dump is reported |
| `test_history_private_sdpa.py` | Private attention dispatch and its CUDA workaround |
| `test_history_sequence_decoder.py` | The decoder through caches, masking, PPO and evaluation together |
| `test_history_large_trunk.py` ‡ | The wider private decision path on CPU: CLI, checkpoint, rejected paths, 2-rank run |

### Training loop

| Files | Covers |
|---|---|
| `test_history_config.py`, `test_advantages.py` | Configuration, CLI help for both trainers, removed options, saved architecture compatibility and advantages |
| `test_learned_tribute_train.py` | Learned tribute/back-tribute training (`--tribute-policy learned`): simultaneous invisibility gate across caches, order-invariant simultaneous GAE gate, forced single-candidate skip, aux-head filtering, exchange metrics and resume contract |
| `test_history_ppo.py`, `test_history_ddp.py`, `test_history_microbatch.py` | End-to-end update, resume, per-epoch global advantage statistics, whole-match and candidate limits, shuffling and balancing, microbatch gradient accumulation, two-rank shutdown and saved counters |
| [test_history_losses.py](test_history_losses.py) | Policy clipping with global advantage statistics, single-row gradients and response masks for exchanges |
| `test_history_environment_seed.py`, `test_history_population_resume.py` | Independent deal streams on restart, archive age and participation across ranks |
| `test_history_checkpoint_writer.py` | CPU staging on the update boundary, a blocked writer during learning, resume, orderly shutdown and write failures |
| `test_borel2_learner_opt.py` | Packed inputs, backward order, refreshed values on completed rows, prefetch across microbatches, auxiliary label reuse and invalidation, two complete updates, two-rank resume and padding |
| `test_borel2_trajectory.py` | Exact replay including completed and retained rounds, state digests, mismatch detection, and truncated traces |
| `test_history_snapshot_greedy.py`, `test_history_rank_encoder.py`, `test_history_round_summary.py` | Joint learner sampling and slot refresh, action probabilities replayed from raw history across weight updates and a full resume, stale-slot refusal, CUDA graph gradients, prefill, grouped projections across sparse slots, pages and round boundaries |
| `test_history_shared_reduce.py` | GPU grouping and CUDA IPC gradients. Covers fused local sums, idle ranks, missing gradients, independent clipping and release of shared buffers |
| `test_history_router_reduce.py` | Ordered two-part IPC reduction, complete backward versus multiple chunks, mixed participation, stable gradient storage and per-rank clipping |
| `test_history_rollout.py`, `test_history_public_batch.py`, `test_history_batch_grouping.py` | Shared buffer exports, event store, prefixes, private target isolation, seat assignment and batch order |
| `test_history_population.py`, `test_history_population_filter.py` | Snapshot opponents, archive order, behaviour probe, failed admission and restore isolation |
| `test_history_gradients.py` | Gradient clipping |
| `test_history_adam_graph.py` | Gradient clipping and fused Adam replay, changing gradient sets, hooks, state reload, learning rates and private or reused gradient storage |
| `test_history_shared_adam.py` | Device leader Adam, bitwise comparison, restoration after errors, and multi-process state parity |

### Caches and speed paths

| Files | Covers |
|---|---|
| `test_history_inference.py`, `test_history_paged_cache.py` § | The batched and paged rollout KV caches, including exact public context row indices across page boundaries and summary wraparound |
| `test_history_host_cache.py`, `test_history_host_rollout.py`, `test_history_preuploaded_lengths.py`, `test_history_transfers.py` | Host-side indexing and host/device copies |
| `test_history_prefill.py`, `test_history_frozen_collection.py`, `test_history_trim.py` | Learner cache prefill, frozen-weight scopes, fixed and free-memory-based CUDA cache trims |
| `test_history_snapshot_batch.py` §, `test_history_snapshot_layout.py`, `test_history_wide_projection.py`, `test_history_cached_sampling.py` | Merged opponent inference, joint learner sampling, grouped CUDA projections, uneven rank layouts, stream padding, weight slots and reuse |
| `test_history_learner_attention.py`, `test_history_learner_layout.py`, `test_history_length_groups.py` | Learner attention batching |
| `test_history_fused_adam.py` | Optimizer order and learning rates, CUDA Adam switches, preserved moments and counters, extended actor resume |
| `test_history_scorer_and_adam.py` | Factorized candidate scorer first layer, auxiliary zero-bridge cleanup, resumed Adam CPU steps |
| `test_history_round_summary.py` | Route A round summaries (`--round-summary-tokens`): default off, causality, seat equivariance, reference vs batched/paged/merged caches and collector over 4+ rounds, page recycling, gradients, training and resume, rejected consumers, DanLM round-0 slab cache |
| `test_history_snapshot_decoder_kv.py` | Snapshot seats' decoder K/V pages (`--rollout-snapshot-decoder-kv-cache`): cached against projected scoring for router and legacy scorers, pruning, invalidation, release, resume |
| `test_history_input_indexing.py` | Snapshot-head slot checks once per frozen collection: bitwise-identical collection, a weight change still fails it |
| `test_history_tf32.py` | `--tf32`: config, resume, checkpoint and manifest record, `NVIDIA_TF32_OVERRIDE` conflicts |
| `test_history_snapshot_offload.py` | Population snapshots on the CPU under fully merged snapshot inference: stacked slot growth in steps of 4 and per-tensor resize, cross-device slots, the cache device guard, identical round-summary and router rollouts, fingerprints, checkpoints and trainer resume (cross-device cases on CUDA only); fault injection in the stacked copy's resize, shrink and slot write; CPU-first memory-mapped checkpoint loading and exact resume |
| `test_history_rank_encoder.py` | `--private-rank-layers` / `--candidate-rank-readout`: default off unchanged (init digests recorded at baed63f), lossless observation split at every level and mask, power order against the engine, candidate rank weights and the exact-zero pass addon, fail-closed scorer, scalar/cache/learner/merged and Route A parity, gradients, steering and DanLM arena callers, trainer save/slim/resume, refusals |
| `test_history_snapshot_greedy.py` | Snapshot seats playing their top candidate (`--snapshot-greedy`): both collector paths agree, the learner still samples, resume and manifest |
| `test_history_collect_profile.py` | Profiling changes nothing |
| `test_paged_attention_integration.py` | Paged attention through the real cache and self-play (CUDA) |
| `test_paged_attention_prototype.py` ‡ | The **current** paged attention reference and kernel: CPU layout checks, CUDA parity |
| `test_history_parallel_norm.py` | Runtime-only LayerNorm controls, sliced head tensors, cutoff shapes, gradient parity and fresh CUDA graph replays |
| `test_history_small_attention.py` | Ordered FP32 rank and board products, layout fallbacks, gradients and CUDA graph replays |
| `test_history_candidate_gate.py` | Candidate FFN residual and channel gate, gradients, layout fallbacks and CUDA graph replays |
| `test_history_summary_pages.py` | Summary page padding, unused pages, sparse slots and version changes |
| `test_history_candidate_ffn.py` | FP32 hidden derivative, five FFN gradients, hook and layout fallbacks, CUDA graph replays |
| `test_history_candidate_report.py` | Long-list report tiles, FP32 sums and gradients, stale rows on changing graph replays |
| `test_borel2_wall.py` | Global effective sample accounting, periodic save timing, paired throughput and GPU cost intervals, duration-weighted process totals, Slurm calendar and storage projections and rejection of unmatched, mixed or profiled runs |
| `test_borel2_run.py` | Borel 2 recipe and runtime flags, six L40S layouts, IEEE to TF32 transitions, MPS device visibility, positional API compatibility, resume and allocation checks, Slurm staging, timing, completion records and checkpoint verification after a stop signal |
| `test_borel2_audit.py` | Offline formal handoffs, pinned recovery reviews after failed syncs, checkpoint protection, evaluation shards and optional local evidence checks |
| `test_borel2_verify.py` | Full checkpoint comparisons across independent file trees, read limits, mutation detection and atomic publication of checksums |
| `test_history_shared_router.py` | Frozen matrix identity and slot isolation, IPC growth with and without reserved slots, grouped scoring and graph replay |
| `test_history_arms_bench.py`, `test_training_revision.py`, `test_history_steady_breakdown.py` | The `bench/` tools |

### Evaluation

| Files | Covers |
|---|---|
| `test_evaluation.py`, `test_batched_evaluation.py` | Duplicate scoring, probes, scalar against batched |
| `test_average_checkpoints.py` | Weighted evaluation copies, input compatibility and provenance |
| `test_history_eval.py`, `test_lineage_eval.py`, `test_paired.py`, `test_checkpoint_average.py` | History-aware evaluators, head to head, paired differences, averaging |
| `test_ladder.py` | Reverse seating with fresh cards, duplicate controls, scoring several lineups on the same pairs, resampling by seat, illegal readings and input identity. Native replay and low declarations require the optional [guandan-rl build](../eval/README.md#local-ladder) |
| `test_actor_artifact.py` | Inference-only export, policy identity, prediction heads, lineage and invalid files |
| `test_learned_tribute_eval.py` | Simultaneous exchange reveal in scalar/batched/DanLM/Botzone/play evaluators, `tribute_policy` override, same-checkpoint learned-vs-heuristic A/B and Botzone masking/export |
| `test_history_pilot.py` ‡ | The frozen evaluator (`eval.history_frozen`): input hashes and seat pairs. Not a training pilot |
| `test_search.py` | Search |
| `test_q_offline.py` | Q-boosting estimator, four-seat chain signs, reruns that differ only through their draws, `eval.q_offline check` on a tiny actor |
| `test_rerun.py` | `eval.rerun` replay with original draws, verified actor exports, replaced weights, changed policy and action settings, point state, order- and batch-independent expansions, seat-model swaps, the old `Rerunner`'s choices with one model, later rounds, tribute and finished seats, round summaries, save and load, CLI |
| `test_exploration_audit.py` | `eval.exploration_audit`: deal-resampled intervals, grouping and statistics on hand-made data, suit-variant merging, transform inverses and transformed deals, symmetry self-checks with a double tribute and on broken replays, critic inputs, smoke tests of all four subcommands |

### External opponents, Botzone and play

| Files | Covers |
|---|---|
| `test_danlm_bridge.py`, `test_danlm_platform.py`, `test_danlm_hand_cache.py`, `test_danlm_fast_obs.py`, `test_danlm_batched_arena.py` | DanLM adapters (the last two partly need DanLM) |
| `test_steering.py` | Steering directions and the DanLM style arena (the end-to-end test needs DanLM) |
| `test_danlm_declarations.py`, `test_danlm_workflow.py` | Wild-card declarations and offline checks of the evaluation workflow |
| `test_danlm_pure.py` | DanLM v1 run by our own code against recorded decisions of the compiled agent (inputs anywhere; Q values, choices and the Linux arena need DanLM's weight file) |
| `test_v1t.py`, `test_ogd_adapter.py` | V1T player; OpenGuanDan adapter |
| `test_botzone_judge.py` | Local referee openings and public resistance information |
| `test_botzone.py`, `test_botzone_engine.py`, `test_botzone_fallback.py` | Botzone protocol, NumPy parity, Python rules against `gd`, fallbacks |
| `test_play_support.py` ‡ | Specific endgame and tribute readings at the training, web table and Botzone entry points |
| `test_play_sessions.py`, `play_client.cjs` | Public views, wild declarations, simultaneous submissions, table locks, hand projections and late client responses (Node.js when available) |
| `test_play_public.py` | Hosted WSGI request boundaries, burst limits, mode capacity, shared inference slots, process inference parity across rounds and incremental replay |
| `test_play_trial.py` | Fixed partner and hidden opponents, opt-in only, replay of flagged decisions, table capacity and expiry, per-browser weighting |
| `test_wechat.py` | `play.wechat` visible-table controller: a transcript built from what a table shows gives the same actor input as the real deal (play and tribute), displayed holdings, wild straight flushes, disambiguation by the next public play |

### Infrastructure

| Files | Covers |
|---|---|
| `test_check_docs.py` | Document and evidence names, index dates, titles, tags and order, UTF-8 and gzip scans, missing and misplaced attachments, links back to the owning documents and the TSV inventory |
| `test_engine_digest.py`, `test_cpu_budget.py`, `test_node_local.py`, `test_velocity_scripts.py`, `test_velocity_dynamic_gpu.py` | Engine digest, CPU planning, cluster staging guards, dynamic 1/2/3-GPU SLURM planner |

`test_borel2_live.py` checks the README curve schedule, score identity, and four SVG variants.
