# train/: module map

[Update flow](#how-a-history-ppo-update-runs) · [Files](#files) · [Borel 2](#borel-2-reference-training) · [Borel 3](#borel-3-reference) · [Config changes](#three-contracts-of-a-config-option) · [Actor checklist](#checklist-adding-a-model-input-or-changing-the-actor) · [Performance options](PERFORMANCE.md)

Borel 1 and 2 run [distributed training](history_ddp.py) over the
[history PPO trainer](history_ppo.py). Its [collector](history_rollout.py)
drives `gd.VecEnv`. Borel 3 has its own [trainer](borel3/ppo.py) and
[collector](borel3/rollout.py). Both paths start from self-play and score
every legal candidate.

Training owns the public event stream, seat replay and training targets. Keep
opponent adapters and checkpoint selection in `eval/`. Benchmarks import the
same runtime switches that the launcher uses.

Modules are called by path from cluster job scripts and local evaluation kits, so do
not rename or move them. See also [eval/](../eval/README.md),
[tests/](../tests/README.md) and [docs/TRAINING.md](../docs/TRAINING.md).

## Shared training code

Use these modules directly when adding a model or evaluator. The history
model, collector and trainer still export the old names for existing callers.

| Change | Owning module |
|---|---|
| Public event tokens and match prefixes | [public_history.py](public_history.py) |
| Decision inputs, candidate slices, padded streams, length groups and position encodings | [common/inputs.py](common/inputs.py) |
| Action features and the 243 fields of the remaining hand, joined in one concatenation for PyTorch scorers | [history_candidates.py](history_candidates.py) (`afterstate_features` with `include_action=True`) |
| Candidate log probabilities and entropy per decision | [common/segments.py](common/segments.py) |
| Public event store, decision rows, trajectory boundaries and learner batches | [common/buffer.py](common/buffer.py) |
| Advantage estimation and simultaneous exchange handling | [advantages.py](advantages.py) |
| Hidden hand counts and team returns | [rollout_targets.py](rollout_targets.py) |
| Value network and optional action values | [common/critic.py](common/critic.py) and [rank encoder](history_critic.py) |

The actor receives the public prefix, the acting seat's own observation and
the legal candidates. The buffer stores the three other hands separately for
the critic and training targets. A single transfer can carry both. In
`training_batch`, only the declared actor fields enter `DecisionInputs`.
Each trainer owns its sampling, loss weights, advantage normalization and
checkpoint format. Keep the Borel 3 path independent
of the history actor, collector, trainer and snapshot runtime.

## How a history PPO update runs

1. [HistoryTrainer](history_ppo.py) collects decisions, records the cache
   counters and optionally plays branches from sampled positions. It keeps
   unfinished rounds across updates and writes checkpoints at update boundaries.
2. [HistoryLearner](history_learner.py) refreshes values for completed rows,
   finalizes advantages, prepares training batches and schedules microbatches.
   It owns gradient accumulation, clipping, the finite check and optimizer steps.
3. [Minibatch losses](history_losses.py) consume the prepared batch. With
   staggered backward, the critic accumulates gradients before actor forward.
   The actor then uses the same sampled actions and public prefixes. Hidden
   hands supply critic features and auxiliary targets only.
4. [HistoryDDPTrainer](history_ddp.py) specializes the same methods for
   distributed updates. A rank without local rows still participates in
   reductions. If the group has a real batch, all ranks step together.
5. The trainer advances counters, prunes old streams and updates the snapshot
   population. [Reporting](history_reporting.py) builds the metrics record
   before the distributed hook adds its fields.

Keep external run scripts on `python -m train.history_ppo` or
`python -m train.history_ddp`. Training modules import implementation helpers
directly. The entry point keeps existing configuration, optimizer and
profiling imports available to older run kits.

### Snapshot sampling and participation

Every archive filter, including the default `thin`, checks a positive
`--population-archive-max-age-updates` at each archive admission. Remove
members strictly older than the limit before applying capacity rules.
Zero keeps the original unbounded sampler. Recent snapshots remain eligible
separately and matches keep their assigned seats. On exact restore an older
`thin` archive that ignored the cap is trimmed as of its last admission.

For participation across ranks and resumes, read `global_snapshot_decisions`
and `global_snapshot_seat_matches` once per update from the writer's metrics.
They count policy calls by row and newly assigned seats respectively, including
both partners and opponents. The totals in checkpoint `progress` cover updates
**after** `global_snapshot_counts_since_update` (zero for a fresh run, the
resume point for a legacy checkpoint). `step_snapshot_*` gives local increments
and `global_step_snapshot_*` their sum across ranks.

Check `global_snapshot_counts_through_update` against the checkpoint update.
Some older trainers preserved unknown counters without incrementing them.
When coverage is incomplete, resume warns and starts a new global count
window. Unmarked totals are accepted if the saved source history shows no
change inside the counted window. This affects reporting only. The original
checkpoints, local population counters, optimizer and sampling state are
preserved. For the formal run use the [offline audit](../docs/TRAINING.md#formal-run-handoff)
to recover counts from local logs across these releases.

The counters inside `population` are local. Only rank zero restores its own
per-identity counts. Other ranks start at zero on resume. In distributed logs
`population.counts_since_update` marks that boundary. Archive replacements,
rejections and age evictions describe the shared archive and survive resume.
For [historical logs](../docs/reports/data/recheck-2026-12-26/population/recount.py),
subtract the previous **writer's** checkpoint value from each rank's segment
end before summing the increments. Exclude any replayed suffix of a failed run.

## Borel 3 reference

The [December 23 design](../docs/reports/borel3-model-design-2026-12-23.md)
has a separate [single-process entry point](borel3/ppo.py). The live Borel 2
recipe, engine, public event schema and historical checkpoints are unchanged.

- [Inputs](borel3/inputs.py) split the engine's 1,849 private-view fields into
  60 seat/rank positions and four seats by default. The 59-position control
  uses 54 faces, four seats and a table.
  `Board.observation()` inverts both layouts. Rank power and legal sequence
  windows are separate features.
- [History](borel3/history.py) rotates public events to the observer. The four
  base layers are shared with the [actor](borel3/model.py). Public queries
  read only their own round. Four summary queries become visible next round.
  Keep one `PublicCache` per match in inference. Learning re-encodes the raw
  prefixes with gradients. Previous-round memory contains summaries only.
- [Attention](borel3/attention.py) reads the full legal list with exact
  afterstates. With `--feedback`, all moves read the board once after the
  four base layers. A single residual projection updates their features
  for all later cycles. The default keeps the original features fixed.
  Over 512 candidates the board accumulates a running maximum,
  denominator and weighted sum across blocks. Each move then queries the board.
  `actor.exits(inputs, (1, 2, 4))` returns results after 6, 8 and 12 layers.
  Each cycle updates the current private board. It does not advance game time.
- [Rollout](borel3/rollout.py) plays one complete round per table with the
  current policy in all four seats. It uses the fixed tribute heuristic and
  publishes forced actions. PPO replays the sampled depth with team GAE and
  the separate 16-slot critic. One optimizer step per epoch accumulates
  chunks capped by decisions, effective history and candidate count. An
  oversized single decision stays intact.
- [Batched histories](borel3/batched.py) are opt-in for the 64-position
  trainer (`--fast`). Rollout batches active observers, reuses summaries for
  a single round and reads each row at its sampled depth. The learner encodes
  each observer's causal public stream once per epoch in groups of up to
  four tables. Decisions gather only their own prefix. Private chunks add
  their gradients at a temporary leaf. Backpropagate the accumulated gradient
  through the shared public graph before clipping and stepping. Long prior
  histories use activation checkpointing. No cached tensors cross a weight
  update. The scalar actor and evaluator still use the reference path.
  [Fixed-depth evaluation](../eval/README.md#primary-evaluation-commands) can
  also opt into batched public history and mixed-depth greedy play.
- `--early-exit` requires `--fast`. During mixed-depth collection each
  decision stops after its sampled number of cycles. Remaining rows gather
  their own public memories and indices into the original move list. All
  boards return to their initial order for one common readout, preserving
  the per-depth RNG calls. Fixed-depth play and PPO replay are unchanged.
- `--batch-branches` requires `--fast` and defaults off. After main play,
  it groups up to 32 forced continuations per batch for greedy play. Each
  line has its own [live public history](borel3/branch_history.py) per
  observer. Only the completed rounds from its original table can be shared.
  Greedy scoring consumes no random draws. If the top two scores are within
  eight FP32 epsilons times the larger of one and the absolute top score,
  the whole line restarts from its root with the scalar cache. This guard
  reduces sensitivity to rounding. It cannot guarantee identical labels on
  every backend, particularly with reduced precision.
- With `--fast --fast-learner`, each public token's attention keys and values
  are projected once per distinct layer used by the current learner group.
  With independent cycles, unused layers keep their gradients unset so Adam
  leaves their weights and moments unchanged on a shallow update. Reads
  still use the decision's own prefix. Single-block chunks reuse the move
  vectors and mask, with explicit FP32 attention. Oversized lists retain
  blockwise normalization. The two board losses are batched across exits.
  Earlier exits skip move readout only when no continuation target needs it.
  [Critic replay](borel3/critic_replay.py) uses CUDA graphs for full critic
  chunks and eager execution for tails, in the original order. Graphs are
  local to the trainer and precision. They read live weights and are rebuilt
  after restore. CPU runs use the eager critic.
- [Auxiliary heads](borel3/auxiliary.py) predict per-face joint holdings,
  each seat's counts at each rank and the consequences of two legal plays.
  The 64-position model uses a shared classifier on the 60 seat/rank vectors.
  The 59-position control pools suits per rank and predicts all four seats
  together. Both count physical cards before play. Public constraints use
  unseen totals, known holdings and remaining hand sizes. Other hands supply
  training labels only for these heads. [Continuations](borel3/play.py)
  use independent copies of the same deal, greedy play and a fixed depth.
  Within one collection, probes and continuations on the same table reuse
  only completed rounds' public summaries, separately for each observer.
  The current round's cache is discarded after each probe or continuation.
  At each new lead the labels use the original mover's perspective. Missing
  targets are masked. Branches never change PPO rewards or add PPO rows.
- The planning experiment uses `--depth 0 --feedback --plan-branches`.
  The collector reserves about half of its existing pair budget for cases
  where the greedy choices after one and four cycles differ. Both choices
  are fixed before play. The future head also learns the relative seat of
  the first finisher from unresolved endgames and preselected full rounds.
  Its optional classifier has a separate seed so that enabling planning
  preserves the initial weights of the other heads.
  Only those full pairs teach the margin. All branch work stays in training.
- With `--plan-branches`, `--prioritize-close` optionally ranks the extra
  positions by the top-two score gap at the depth sampled during play.
  It keeps up to 32 positions per requested disagreement and still checks
  at most four per slot in total. The ordinary slots remain uniform. This
  selects different auxiliary targets and can change subsequent updates.
- `--prioritize-endgame` requires `--plan-branches` and ranks the extra
  positions by a [public decision profile](borel3/screening.py): endgame
  (minimum hand `<= 9`), following an opponent (public trick holder in
  `obs[959:963]`), and play-versus-pass among the top two logits, then the
  top-two gap. It uses the same 32-position reservoir and four-probe cap,
  leaves uniform slots untouched and falls back to the ordinary order. It is
  off by default.
- `--critic-distill-coef` (with `--critic-distill-points`, `--critic-distill-top-k`,
  `--critic-distill-beta`, `--critic-distill-deep-only`) adds training-only
  online 1-ply privileged [critic counterfactual supervision](borel3/critic_teacher.py)
  over top-K candidates (`softmax(log_pi + beta * V)`) for the deepest executed
  exit, using an independent reservoir and leaving default runs unchanged.
- Checkpoints use `borel3_ppo_v1`. Save and resume require each table to be
  at a fresh deal, before any exchange or play. Public round numbers must span
  the previous rounds of that match in order. The checkpoint omits unfinished
  rollouts. Branches can still copy a mid-round table after exchanges settle.
  The [scalar evaluator](../eval/borel3.py) loads only the actor for play
  and preserves the caller's CPU RNG state. Legacy caches, merged snapshots, actor CUDA graphs
  and the NumPy exporter are unsupported. See [commands and scope](../docs/TRAINING.md#borel-3-reference-and-gpu-checks).

## Files

For the current training path, see [Borel 2](#borel-2-reference-training). The labels below describe Borel 1.
**prod** marks the path used by Lemma and Theorem in the December 13 checkpoints.
**opt-in** marks an optional implementation. **diag** marks a diagnostic or experiment.

### Entry points and configuration

| File | Status | What it is |
|---|---|---|
| `__init__.py` | - | Package marker |
| `history_ddp.py` | prod | `python -m train.history_ddp`: one trainer per rank, gradients averaged over ranks. All ranks agree on rank 0's lineage before creating the population or writing the first event. At startup and after each update a single Gloo MAX over signed pairs checks the minimum and maximum FP64 sum of each parameter tensor. Nonfinite or unequal sums fail on all ranks |
| `history_shared_reduce.py` | prod | `--ddp-backend ipc` packs gradients into per-rank CUDA buffers. Leaders sum locally in rank order and use NCCL between cards. Each peer owns one IPC handle per shared allocation. Release borrowed tensors before the owners exit |
| `history_router_reduce.py` | opt-in | Reduce a complete candidate-router gradient slice while the remaining backward kernels are running |
| `history_shared_router.py` | opt-in | Device-local storage for identical historical candidate projections, separate current-policy slots and private per-rank layouts |
| [history_ppo.py](history_ppo.py) | prod | Session, collection and update lifecycle, checkpoint timing and the single-process CLI |
| [history_learner.py](history_learner.py) | prod | Value refresh, batch scheduling, prefetch, backward and gradient reduction hooks |
| [history_losses.py](history_losses.py) | prod | Policy clipping, entropy, response and auxiliary losses, critic supervision |
| [history_optimizer.py](history_optimizer.py) | prod | Adam construction, step placement, moment ownership and parameter mapping for added heads |
| [history_resume.py](history_resume.py) | prod | Checkpoint payload, effective configuration, identity checks and state restoration |
| [history_checkpoint_writer.py](history_checkpoint_writer.py) | opt-in | Bounded writer for [periodic checkpoint copies](PERFORMANCE.md#periodic-checkpoint-copies) |
| [history_runtime.py](history_runtime.py) | prod | Actor kernel switches, learner graphs, collector setup and CUDA memory trimming |
| `history_config.py` | prod | Run options. Field declarations generate CLI flags, resume overrides, launcher switches, stored policy inputs and collector settings |
| `config/architecture.py`, `config/validation.py` | prod | Shared policy constraints and ordered checks on a full training configuration |
| `config/options.py`, `config/compatibility.py` | prod | Rule and archive options, reward records and accepted values for retired checkpoint keys. All modules in `config/` use the standard library only |
| `history_reporting.py` | prod | Effective run manifest, critic calibration, learned tribute and per-update metrics |
| `history_profiling.py` | diag | Optional cProfile runs and per-phase torch profiles |
| `checkpoint_average.py` | diag | Mean of N checkpoints of one lineage, for evaluation only (cannot be resumed) |

### Model and inputs

| File | Status | What it is |
|---|---|---|
| `history_policy_config.py` | prod | Stored architecture, compatibility defaults and `config_record` |
| `history_model.py` | prod | History actor, layer registration, reference forward and sampling. Preserves the original checkpoint API |
| `actor/decisions.py` | prod | Private queries over public prefixes, including length-grouped attention and decoding |
| `actor/scoring.py` | prod | Full legal-action scoring, grid exchange, fusion and optional predictions. All layers stay registered on `HistoryActor` |
| `actor/checkpoint.py` | prod | Actor-only reconstruction for inference, full training checkpoint I/O, slope changes and adding auxiliary heads |
| `history_decoder.py` | prod | Multi-layer private cross-attention decoder; observation masking (`--private-obs-mode`); the extra step bucket for round summaries |
| `history_round_summary.py` | prod | **Round summaries** (`--round-summary-tokens`): the `RoundSummarizer`, the host planner and reference forward that cut a match into rounds, and the pieces the caches share (`RoundStreamView`, `extend_round_items`). See [round summaries](#round-summaries) |
| `history_attention.py` | prod | Causal and private attention calls (SDPA, PyTorch's attention kernel) |
| `history_activation.py` | prod | ReLU or leaky ReLU, shared by actor, critic and fast paths |
| `history_candidates.py` | prod | Extra candidate-scorer inputs (afterstate, context) and the critic's seat inputs |
| `history_rank_encoder.py` | prod | 15-rank structured private frontend (`--private-rank-layers`): the lossless 16-drawer split of the observation, `RankFieldPrivateEncoder`, the candidate rank readout (`--candidate-rank-readout`) and the stacked forward for merged snapshots |
| `history_critic.py` | opt-in | 16-slot four-hand rank-field critic (`--critic-rank-layers`, Borel 2 component 6a): organizes the observation and three hidden hands into 15 rank drawers plus one global drawer (training-only) |
| `history_candidate_router.py` | prod | Multi-round ISAB candidate/board interaction head (`--candidate-router-rounds`), one independent module per round |
| `history_parallel_norm.py` | prod | Optional FP32 Q/K LayerNorm statistics and gradients for the learner. See [runtime controls](PERFORMANCE.md#parallel-layernorm-gradients) |
| `history_small_attention.py` | prod | Opt-in ordered FP32 products for the private rank encoders and the candidate board during learning |
| `history_candidate_gate.py` | prod | Opt-in candidate residual and FP32 channel gate with first-order derivatives |
| `history_candidate_router_kernel.py` | prod | Pure-FP32 Triton report/feedback forward and backward kernels (`--candidate-router-triton`, CUDA only) |
| `history_aux.py` | prod | Auxiliary prediction heads and their labels and losses |
| `history_response.py` | prod | Labels for the opponent-response and next-trick-leader heads, from public events |
| `public_history.py` | prod | Public event tokens, `TOKEN_SCHEMA_VERSION`, per-match streams and shared packing of incremental public events |

### Rollout, population and losses

| File | Status | What it is |
|---|---|---|
| `history_rollout.py` | prod | `HistoryCollector` owns the step order, batched transfers, buffer writes and environment advance |
| `rollout/seats.py`, `rollout/planning.py` | prod | Assign one policy per seat and match. Keep hidden targets for storage, explicitly select public history, acting-seat inputs and all legal candidates for upload |
| `rollout/inference.py`, `rollout/cache.py` | prod | Score separate and merged groups in sampling order. Keep cache entries per policy, release stale pages and invalidate the learner after each update |
| `rollout/validation.py`, `rollout/metrics.py` | prod | Validate the actual collector, device and kernels. Track collection counts and optional phase timings |
| `history_population.py` | prod | Own-lineage snapshot assignment, admission, counters and lifetime. A failed snapshot cannot consume an identity or become eligible for play |
| `population/archive.py`, `population/probe.py` | prod | Deterministic archive selection, self-play probe sampling and public probe inputs. Preserve slot order and tie breaks when replacing a member |
| `population/weights.py`, `population/checkpoint.py` | prod | Frozen actor copies, historical weight digests over contiguous CPU buffers without a second byte copy, exact population restore and adoption under changed archive settings |
| `advantages.py` | prod | NumPy advantage estimation |
| `q_boost.py` | opt-in | Q-boosting advantages and critic targets (Fan and Farina 2026), used by `eval/q_offline.py` and online `--vrpo` (`SequenceRolloutBuffer.finalize_vrpo`) |
| `q_critic.py` | diag | Candidate-scoring Q critic warm-started from the V critic (flat MLP or structured rank critic) and `expected_value`, used by `eval/q_offline.py` and online `--vrpo` |
| `history_gradients.py` | prod | Gradient clipping that reuses the norms for logged metrics |
| `history_clip_graph.py` | opt-in | Replay actor and critic clipping within a PPO update. Keep the usual CPU finite check |

### Inference caches and speed paths

For switches, prerequisites, graph bounds and fallback behavior see the
[performance reference](PERFORMANCE.md). The specialized paths include
[grid attention](history_grid_kernel.py), [candidate reports](history_candidate_report.py),
[partial gradients](history_candidate_partials.py), [activation gradients](history_candidate_ffn.py),
[decoder](history_decoder_graph.py) and [summary replay](history_summary_graph.py)
with [page storage](history_summary_pages.py). Optimizer steps can use
[Adam replay](history_adam_graph.py) or [shared state](history_shared_adam.py).

Each of these must compute the same function as `history_model.py` (some differ only in
floating-point summation order). Background: [docs/topics/training-speed.md](../docs/topics/training-speed.md).

| File | Status | What it is |
|---|---|---|
| `history_inference.py` | prod | **"cache" 2**, batched KV (attention key/value) cache: one set of tensors per policy and match. Base class of 3; also used by `eval.batched` and search |
| `history_paged_cache.py` | prod | **"cache" 3**, the same computation stored in pages of one shared pool (`--rollout-paged-cache`). With `--rollout-decoder-kv-cache` (learner) or `--rollout-snapshot-decoder-kv-cache` (snapshot seats) the pages also hold each private-decoder layer's projected key/value, written once per token instead of re-projected at every decision |
| `history_paged_attention.py` | prod | Backend choice for attention read straight from the pages (`--rollout-triton-paged-attention`) |
| `history_paged_attention_kernel.py` | prod | Triton IEEE FP32 paged attention (CUDA only). At depth 128, devices with less than 72 KiB shared memory per block use 32 keys per tile. All Borel 2 calls use the original 64-key tiles |
| `history_learner_graphs.py` | opt-in | CUDA graph replay for the learner's rank encoder, causal public stream and round summarizer. Larger inputs run the original modules. Each backward completes before the next replay |
| `history_grouped_graph.py` | prod | `--rollout-grouped-graph` replays merged grid and router calls on CUDA. See [bounds and fallback](PERFORMANCE.md#merged-grid-and-router-graph) |
| `history_rank_graph.py` | prod | `--rollout-rank-graph` replays the merged private rank reader. See [bounds and fallback](PERFORMANCE.md#merged-grid-and-router-graph) |
| `history_append_graph.py`, `history_append_store.py` | prod | `--rollout-append-graph` captures grouped public event projection, paged attention and masked cache writes |
| `history_grouped_router.py` | prod | `--rollout-grouped-router` runs the candidate router and belief grid on real rows with separate projection weights per policy. The rank encoder and merged Triton paged cache reuse these kernels when padding is heavy. Requires CUDA and Triton. Grouped projections use IEEE FP32 by default |
| [history_snapshot_weights.py](history_snapshot_weights.py) | prod | Validate architectures and maintain the stacked weight slots in `SnapshotHeads` |
| [history_snapshot_layout.py](history_snapshot_layout.py) | prod | Plan row, stream and candidate indices and padding for merged calls |
| [history_snapshot_router.py](history_snapshot_router.py) | prod | Bucket candidates and run the stacked candidate router |
| `history_snapshot_batch.py` | prod | One merged actor call over the stacked weights of all snapshot opponents (`--batch-snapshot-policies`). With `--batch-snapshot-encoder` too, the stacked copy (`SnapshotHeads`, grown 4 slots at a time) is the only one on the GPU: the trainer keeps population snapshots on the CPU (`HistoryPopulation(snapshot_device="cpu")`) |
| `history_transfers.py` | prod | Packs mixed-dtype arrays into one host/GPU copy |

`--rollout-joint-learner` puts the learner in a separate slot of that same
forward pass. Every identity has its own public history. They share page
storage, and clearing the learner's entries leaves all snapshot pages intact.
The learner samples even when the snapshots are greedy. Only learner rows
reach PPO. At the end of collection, `invalidate_learner_cache` clears both
the learner's history and its slot in `SnapshotHeads`. The next collection
copies current weights. Keep that explicit invalidation when changing the
optimizer. Fused Adam can update the underlying storage without advancing
PyTorch's parameter version counter.
As a backstop, the first learner lookup of each collection that keeps
its slot instead of rewriting it compares the stacked copy with the live
weights (`SnapshotHeads.stale`) and raises if they differ. In normal training
the slot was just rewritten, so the comparison does not run.

### Shared utilities

| File | Purpose |
|---|---|
| `model.py` | Dense layers and the first highest-scoring index in each set of legal plays |
| `ckpt.py` | Atomic checkpoint save/load and random state |
| `history_events.py` | Shared scalar engine events, including forced passes and simultaneous exchange settlement. Evaluators can still import them from `eval.history_events` |
| `rerun.py` | In-memory seat models, ordered legal choices and continuation from recorded states. Offline Q replay shares the same public-event handling and actor inputs. The [evaluation wrapper](../eval/rerun.py) owns checkpoint imports and commands |
| `rollout_targets.py` | Counts of the other hands in relative seat order and validated terminal team rewards. Hidden counts are critic inputs or auxiliary labels |

The [evaluation guide](../eval/README.md#historical-evaluations) explains how to reproduce pre-Borel runs.

## Where the training recipe lives

There is **no config file** for the Transformer. A run is defined by command-line flags:
`python -m train.history_ddp --help`. Each run option is a `HistoryPPOConfig` field
(`history_config.py`) whose flag `build_parser` generates; `history_ddp.build_parser` adds
`--world-size`, `--spread-gpus`, `--ddp-backend` and the `--ddp-global-minibatch` field. See the [formal recipe](../docs/TRAINING.md#3-the-live-recipe) and [Velocity presets](../docs/TRAINING.md#borel-2-on-velocity).

## Three contracts of a config option

An option is declared once, as a `HistoryPPOConfig` field made with `_opt`
(`history_config.py`): default, help text, choices and routing metadata. The field `foo_bar`
becomes the flag `--foo-bar` (a `bool` is an off-by-default switch); `resume=True` puts it
in `RESUME_OVERRIDES`; `policy=True` copies it into `policy_config()` (a field name instead
of True copies it only while that switch is nonzero, as the router and rank-field sizes
are). The option then matters in three places:

| Contract | Where | Consequence |
|---|---|---|
| Fresh run | The `_opt` declaration; checks in `config/validation.py`, architecture rules in `config/architecture.py` (shared with `HistoryPolicyConfig`) | Defines a new lineage |
| Stored architecture | A `HistoryPolicyConfig` field (`history_policy_config.py`) of the same name, filled by `policy_config` and saved as `model_config` through `config_record`; declare it with `_arch(default)` so the record omits it while it is off (`_arch(default, "switch")`: while that switch is off) | Loading calls `HistoryPolicyConfig.from_record(model_config)`: removing or renaming a saved field breaks old checkpoints unless it is listed in `RETIRED_POLICY_KEYS`; changing a default changes the meaning of checkpoints that omit it |
| Resume | `resume=True`, used via `--resume-set KEY=VALUE`, typed by the field's annotation | The saved `config` replaces the command-line one; only `--updates` and these keys can change it. Absent saved keys take today's defaults, unknown ones are ignored (`HistoryPPOConfig.from_payload`) |

`tests/test_history_config.py` pins the generated flags, resume keys and the live recipe's
`config_record`.

`quiet=True` (Borel 2 options, December 2026) keeps an option out of the stored `config`
of checkpoints and manifests while it holds its default (`config_dict`), so a run with
every Borel 2 switch off writes the same records as before they existed. Loading fills
absent keys with today's default as for any option.

`_runtime_switch` declares a keyword-only performance flag with `resume=True`,
`quiet=True` and a default of `False`. The corresponding new collector arguments
are also keyword-only. This keeps the original positional calls to
`HistoryPPOConfig` and `HistoryCollector` valid, including all arguments
through `tribute_policy` on the collector.

Use `collector=True` for a static setting passed to `HistoryCollector`. The
keyword is the field name with a leading `rollout_` removed. Live objects,
callbacks and per-update profiling stay in `history_runtime.make_collector`.

`_runtime_switch` also sets `runtime=True`. Only mark an option this way if
the Borel 2 segment launcher and the benchmark comparators may vary it while
keeping the recipe fixed. These fields form `history_config.RUNTIME_FLAGS`.
Each caller checks its own recipe and precision constraints. General
`--resume-set` eligibility comes from the config fields' `resume` metadata.

When removing an option, list its stored key and inactive value in `config/compatibility.py`
under `RETIRED_OPTIONS` for runs or `RETIRED_POLICY_KEYS` for stored architectures. A stored config with
that value loads with the key dropped; any other value is refused with an error naming the
key. `tests/test_history_config.py` rebuilds the stored configs of the kept checkpoints
under `.work/` (skipped where absent). Options removed on December 9, 2026: the window
control (`window` stays a field that must be 0), the planted-habit diagnostic and style
input, private Q/K norms and split fusion, shared router rounds and the evaluation
`loop=K:` depth, the explicit response bridge (`response_bridge` weights stay in the
model, unused), rollout temperature/epsilon and the behaviour-weight cap, the
learning-rate decay, `--init-checkpoint`, the merged-snapshot schedule, a separate
rollout device, `--ddp-backend nccl`, the observation-mask warmup and `private_only`
mode, and `normalize_advantages`. `--obs-mask-warmup-updates` still parses at 0.

Two resume keys change the model: `aux_heads` (heads can only be added, `extend_actor`)
and `negative_slope` (same weights, different function, `with_negative_slope`). Some
others, such as `wild_usage`, `snapshot_updates` or `snapshot_greedy`, change training dynamics.

### Checkpoint contents

- `checkpoint_payload` (`actor/checkpoint.py`): `stage`, `lineage`, `init`, `teacher`,
  `token_schema`, `seed`, `model_config`, `model`, `critic`, `optimizer`, `config`,
  `progress`, `rng`. `ckpt.save_checkpoint` adds `schema_version`.
- `HistoryTrainer.payload` updates elapsed time and calls `training_payload`
  in [history_resume.py](history_resume.py). The record also contains `population`,
  `run_identity`, `resume_count`, `source_changes`, `config_changes`; the RNG record
  gains `sampler` and `sampler_device`, and `float32_precision` records the requested
  and effective FP32 matmul precision (`--tf32`, `history_transfers.float32_precision_record`).
- `--fused-adam` is a CUDA-only optimizer setting. The default uses ordinary Adam.
  `_restore_adam` in [history_optimizer.py](history_optimizer.py) takes the requested implementation before loading the
  saved parameter groups, so the step counters follow the implementation when switching.
  This applies to both optimizers and to an extended actor.
- `load_resume` reads onto the CPU, validates overrides and constructs the
  effective architecture. `resume_changes` checks source, engine and token
  identities before device setup. `restore_training_state` restores Adam,
  progress and the population before restoring random state. Release the
  mapped checkpoint before rebuilding environments and caches.
- Averaged checkpoints and new slim copies without optimizer or random state
  are evaluation-only. Legacy slim copies with both states still go through
  the usual resume checks. A run using snapshots needs its saved population.
- `history_actor_from_payload` reconstructs the CPU actor from either a validated
  training checkpoint or a Borel inference file. The latter has a separate
  `borel.actor.v1` marker, no optimizer or critic, and cannot resume training.
  Rebuilding a saved actor or critic, including a change of activation slope,
  preserves the caller's CPU random state. Training restores its saved random
  state separately after loading the optimizer and population.
  Keep default-off fields out of `config_record` to preserve the exported policy
  identity. See [export and verification](../eval/README.md#inference-and-result-files).
- Contents are tensors, NumPy arrays and primitive values. No project class is pickled:
  classes are rebuilt by today's constructors, so parameter names, constructor defaults
  and the forward math are the compatibility surface.

## Checklist: adding a model input or changing the actor

Rules first:

- **Default off**, so existing checkpoints load unchanged: declare the field with `_arch`
  so `config_record` omits it while off, and create new modules only when it is on (module
  construction order also fixes the initial weights of a seed).
- Actor inputs and public caches must contain nothing private to another player.
- The actor's forward pass exists in **several parallel implementations**. Each one must
  implement the change or reject the configuration with an error.

Steps, in order:

1. **Source of the input.**
   - Derived in Python from existing `obs`/`cand`: `history_candidates.py` (candidate
     and critic inputs) or `history_decoder.py` (observation masks).
   - From the engine: `cpp/include/gd/encoder.h`, `cpp/src/encoder.cpp`,
     `python/bindings.cpp` if the API grows, rebuild; update `*_OBS_KEEP_SLICES` in
     `history_decoder.py`, `eval/botzone/pyengine.py` if Botzone needs it, and
     `tests/test_encoder_golden.py`. A changed observation or action width does not
     load old weights.
   - From the public stream: `public_history.py`. Bumping `TOKEN_SCHEMA_VERSION` makes
     the loader refuse every existing checkpoint.
   - **Any change to `cpp/include/gd/*.h` or `cpp/src/*.cpp`** (except `search.h` and
     `search.cpp`) changes the engine digest (`infra/history_artifacts.py`).
     Checkpoints then resume only with `--allow-engine-change`, which is for edits
     that leave game dynamics unchanged.
2. **Config:** `history_config.py`: one `_opt` field with `policy=True` (flag and
   `policy_config` follow), validation including incompatible combinations (architecture
   rules in `check_architecture`), `resume=True` only if switching mid-run is intended.
3. Update the stored architecture in `history_policy_config.py`, the actor in
   `history_model.py` (`decision_states`, `candidate_features`, `candidate_outputs`),
   the relevant paths in `actor/decisions.py` and `actor/scoring.py`,
   and the affected readers in `common/critic.py` or `history_decoder.py`.
4. **A new per-decision tensor** goes into `common/inputs.py` (`DecisionInputs`) and every place that builds
   or copies one:
   - training: `common/buffer.py` (storage and `training_batch`), `rollout/planning.py` (uploads), `rollout/inference.py` (`_infer_group`),
     `population/probe.py` (`freeze_decision_inputs`, `decision_inputs_on_device`,
     `serialize_`/`deserialize_decision_inputs`: the behaviour probe is saved in
     checkpoints);
   - evaluation: `eval/history_policy.py` (`decision_inputs`, `batch_inputs`),
     `eval/batched.py`, `eval/danlm/batched_arena.py`.
5. **Parallel forward implementations:**

   | Implementation | What to do |
   |---|---|
   | `history_snapshot_batch.py` | Reimplements the decision path over stacked weights. Update `merged_log_probs` and check the layout, router and the parameter lists and `validate_actor` in `history_snapshot_weights.py` |
   | `history_grouped_router.py` | Keep the grouped projection layout and the choice of row or candidate identity in sync with the router. Check slot reuse, gaps, unequal candidate counts, logits, rank features and new event projections against the padded path |
   | `history_learner_graphs.py` | If the rank encoder, public stream or round summarizer changes, check the live parameter list, static input shapes, padding and gradient accumulation across replay and eager chunks |
   | `history_inference.py`, `history_paged_cache.py` (`_append`, `_merged_append`), `SlabHistoryCache` in `eval/danlm/batched_arena.py` | Only if the public stream **encoder** changes: the encoders share `public_history.append_events` for new events and BOS. Both paged paths use `_prepare_writes` and `_append_attention` |
   | `history_paged_attention.py`, `history_paged_attention_kernel.py` | Only if the encoder's **attention** itself changes: they recompute it straight from the cache pages (FP32, head depths in `DEPTHS`). `require_triton` refuses what they do not support |
   | Round summaries, `round_summary_tokens > 0` (all of the above) | Implemented in the reference forward, `BatchedHistoryCache`, `PagedHistoryCache` (page span, decoder K/V pages), learner prefill, the merged snapshot encoder and its decoder K/V, the collector and the learner. The DanLM `SlabHistoryCache` serves round 0 only. The NumPy player requires a decoder actor. The forked search cache supports single-round continuations |
   | Rank field frontend, `private_rank_layers > 0` | The reference model and the merged snapshot head (`rk.*` / `rr.*` stacked tensors, each layer's two attention bias tables pre-assembled per round level when a slot is written; `rank_field_stacked`). NumPy Botzone supports the rank frontend on decoder actors, including candidate rank readout with the router. `tests/test_history_rank_encoder.py` checks export |
   | `eval/botzone/numpy_actor.py` | Pure NumPy actor for Botzone, including the Borel 2 grid and seat reviews. `validate_architecture` rejects Borel 3 at export and load. For a supported extension, check `POLICY_PREFIXES` in `eval/botzone/export.py` and add parity coverage in `tests/test_botzone.py` |

6. **Callers of the scorer.** Check these when `candidate_logits` / `candidate_outputs`
   gain an argument (verify with `grep -rn "candidate_" train eval play`):

   | Call | Callers |
   |---|---|
   | `candidate_outputs` | `history_losses.py` (`minibatch_loss`) |
   | `score_candidates` (all logits and their decision indices) | `act`, `candidate_log_probs`, `history_reporting.py`, `rerun.py`, `eval/batched.py` |
   | `candidate_logits` (callers that also use the decision state) | `score_candidates`, `eval/danlm/batched_arena.py`, `eval/search.py`, `play/ttigd_calibrate.py` |
   | `candidate_log_probs` (wraps the above) | `history_model.py` (`act`), `history_losses.py`, `history_learner.py`, `population/probe.py`, `play/server.py` |

   `HistoryPolicyConfig.greedy_from_logits` selects how the actor, merged snapshots
   and replay break near-ties that become exact ties after FP32 normalization.

   An actor with `candidate_rank_readout` needs the rank tokens of the same call: pass
   `rank_out=actor.rank_out()` to `decision_states` and `rank_tokens=actor.rank_tokens(rank_out)`
   to `candidate_logits` / `candidate_outputs`, which raise without them (fail closed).
   Wrappers that replace `decision_states` (`eval/steering.py`) forward keyword arguments.

   For critic inputs, also check `history_learner.py` (`critic_seats` and value refresh),
   `history_losses.py` (`critic_loss`) and `history_rollout.py` (`seat_features`).
7. **Tests.** Follow `tests/test_history_candidate_features.py` (and
   `tests/test_history_negative_slope.py`): option off is the unchanged model; the
   input reads only permitted information; CLI, resume and Botzone boundaries; scalar,
   cached and merged paths match the reference; fast paths match the learner. CUDA
   cases skip on a CPU host, so a green local run does not check them.
8. Update [docs/TRAINING.md](../docs/TRAINING.md) if the recipe or a flag changes.

## Round summaries

`--round-summary-tokens K` (a positive multiple of 4, 4 recommended; default 0 = off) turns the
private decoder's whole-match memory into **the current round as raw events plus K summary vectors
per finished round**. Design and measurement plan:
[docs/reports/round-summary-plan-2026-12-06.md](../docs/reports/round-summary-plan-2026-12-06.md).
A decision of round `r` that has seen `p` events of its round reads

```
[BOS, Z_{r-n} .. Z_{r-1} (K vectors each), H_r[1..p]]      n = min(r, --max-rounds)
```

`H_r` is the causal encoding of round `r` alone (positions restart at BOS each round); `Z_k` is the
`RoundSummarizer` of `H_k`: K/4 queries per seat, attending only through seat biases relative to
the query's own seat, so rotating the seats of a round rotates its summaries (tested to 1e-6). The
decoder's visibility rule is unchanged (`position <= prefix`), with the *effective* prefix
`n*K + p`. Everything is built from public events only.

Rules every caller must follow:

- **`DecisionInputs.round_index` is required** and is never inferred: the first decision of a
  round has no event of that round yet, so the last token names the wrong round. `prefix` stays the
  public prefix; the effective prefix travels in
  `StreamBatch.context_prefix`. Rounds above 253 are rejected.
- **Caches encode the current round only.** `BatchedHistoryCache.encode` and `merged_encode` take
  `decision_rounds` / `rounds`; when a match enters a new round the cache summarizes the finished
  round in one batch, stores `Z` (paged: `PagedEntry.sum_pages`, ring slot `k % max_rounds`) and drops
  the old round's pages, so the pool holds at most the summary ring plus one round per match. They
  return compact contexts `[BOS, summaries, current events]`.
- **The learner and every uncached caller** use the reference forward (`decode_round_states`):
  rounds are cut once per (match, round) however many decisions read them, encoded, and summarized
  with gradients; the next-event head reads the raw positions of the rounds a decision actually sees.
- Merged snapshot inference stacks the summarizer's weights per identity (`SnapshotHeads`,
  `rs_*` tensors); `merged_summarize` and the per-identity decoder K/V projection of the summary rows
  reuse the same stacked code (`summarize_stacked`).

Learner prefill batches public streams before the first decision of a collection. It uses the
last visible event's round (zero for an empty stream). The decision still supplies its own
round so the first play after a boundary gets the preceding round's summary.

Round summaries are fixed at initialization. A value of 0 omits them from `config_record`
and preserves old checkpoints. The forked search cache checks the whole public prefix
and shares one snapshot of the finished rounds across all its branches. A fork only
extends the root round. Prefill the live match again before forking a new round. The NumPy
Botzone player supports them on decoder actors, and the DanLM arena serves round 0 only
(a DanLM game is one round). Acceptance is `tests/test_history_round_summary.py`.

## Borel 2 reference training

For the eight-process formal run and TF32 resume settings, see the
[operator guide](../docs/TRAINING.md#borel-2-on-velocity). The following single-process starting configuration uses the
Lemma-sized trunk and optimizer. Supply the device, output, seed, updates, batch
sizes and checkpoint cadence separately. A short Colab rehearsal tested this grid
and its 100-update teaching warmup on CUDA. Record the chosen batch sizes,
snapshot and cache settings, precision and dependencies alongside the run.
Use the matching
source manifest for each checkpoint. Start any new training run from scratch
with a new seed and output directory.

```sh
--width 128 --layers 4 --heads 8 --max-rounds 16 \
--private-decoder-layers 3 --private-query-slots 4 --round-summary-tokens 4 --round-summary-layers 2 \
--private-hidden 1024 --private-layers 3 --trunk-hidden 2048 --private-obs-mode full \
--private-rank-layers 4 --private-rank-width 192 --private-rank-heads 8 --candidate-rank-readout \
--action-width 256 --fusion-width 1024 --negative-slope 0.01 --hidden-norm --candidate-afterstate \
--candidate-router-rounds 4 --candidate-router-width 384 --candidate-router-heads 8 --candidate-router-slots 8 \
--grid-layers 2 --grid-width 128 --grid-reviews 1,3 \
--critic-rank-layers 4 --critic-rank-width 256 --critic-rank-heads 8 --critic-seat-identity \
--aux-heads next,belief,outcome,lead --aux-coef 0.1 --aux-warmup-updates 0 \
--response-mode auxiliary --response-coef 0.1 --learner-chosen-response \
--critic-teaching --teaching-warmup-updates 100 \
--lr 0.00015 --critic-lr 0.0003 --entropy 0.03 --clip 0.2 --value-coef 1.0 \
--epochs 2 --gamma 1.0 --gae-lambda 0.95 --grad-clip 10 \
--snapshot-updates 2 --population-recent 4 --snapshot-probability 0.5 --snapshot-greedy \
--population-archive-every 32 --population-archive-size 16 --population-archive-share 0.5 \
--population-archive-filter nearest_pair --population-archive-min-tv 0.05 \
--rollout-kv-cache --rollout-paged-cache --rollout-decoder-kv-cache
```

[The grid](history_grid.py) starts from the private decoder state and the
15 rank tokens. Four relative-seat readers attend to BOS and their seat's events
and summaries. Four free readers see all visible positions. Row and column
attention mix the 60 cells. The shared state includes all eight readers and
per-player cell means, so pass gets grid information too. Played ranks also
carry the four seats in order through the existing candidate readout.

Each board reads the grid before scoring. After rounds 1 and 3 every advisor
queries the same projected public keys and values with four separate seat masks.
The three inter-round writes use a learned per-channel gate starting at 0.1.
Use an empty `--grid-reviews ''` for no reviews on a fresh run. The per-call
`GridContext` travels through `rank_out` and stays private. Merged snapshot
inference can include the learner with `--rollout-joint-learner`. Paged
decoder K/V caching also stores the grid's public history projections. With
merged encoding, inference reads both sets of projections from the pages and
skips gathering the encoder memory. The grouped Triton rollout path supports
IEEE FP32 by default and TF32 with `--tf32` on NVIDIA Ampere or newer. For
grid depths above 64, the seat-review K/V backward kernel uses four warps on
GPUs with less than 80 KiB of opt-in shared memory per block (including T4)
and eight elsewhere. This keeps the original FP32 arithmetic and tile sizes.
Learner graphs cover the existing encoders. The [NumPy Botzone player](../eval/README.md#deployment-not-evaluation-botzone)
recomputes the private grid for each decision without the teaching head.

The optional teaching head reads the grid entering round 4. It predicts the
16 normalized, detached critic slots before flattening. PPO logs `teaching_loss`
(mean over decisions, slots and features) and `teaching_coefficient`
(0.10 times the fraction of warmup updates reached, capped at 0.10, zero
warmup means full weight immediately). Each collection with at least one
optimizer step advances `progress.teaching_updates` once, regardless of the
number of minibatches or epochs. Empty collections still count toward
`--updates` and the checkpoint cadence. Older teaching checkpoints without
this counter retain their previous schedule position if they have trained
on any samples, otherwise they start at zero.

Only the value loss updates the critic. Omit `--critic-teaching`
to train the same grid without this loss. For the five-task reference with
the same critic, also omit the three grid flags.

## Borel 2 training aids (default off)

Additions from the Borel 2 component brief
([docs/reports/borel2-components-brief-2026-12-16.md](../docs/reports/borel2-components-brief-2026-12-16.md)).
Every switch is off by default; with all of them off, initial weights, rollouts, RNG
consumption, losses, updated weights, `config_record` and stored configs are unchanged
(`tests/test_history_borel2_heads.py`). None of them has training evidence yet.

### Card-count and can-beat heads (`--aux-heads ...,rank_count,can_beat`)

Two more training-only heads in `history_aux.py`, enabled through `--aux-heads` like the
others and weighted by the shared `--aux-coef` / `--aux-warmup-updates`:

- `rank_count` reads the decision state and predicts, for each other seat, how many cards of
  each of the 13 ranks (0-8), each joker (0-2) and the wild heart card (0-2, also counted in
  its rank) it holds. Targets come from the stored hidden hands (`row["hidden"]`). Counts
  that the public totals rule out (more than the seat holds, more than are unseen, fewer than
  forced) are masked out of the softmax. `rank_count_baseline` is the loss of guessing from
  those totals alone (hypergeometric), the number to beat.
- `can_beat` reads the scorer input of a few candidates and predicts, per other seat, whether
  that seat could answer the candidate on top of the trick: no answer / bomb only / an
  ordinary answer, plus whether some answer empties the seat's hand. Labels come from the
  engine's legal moves on the hidden hand (`gd.can_beat_labels`, `python/bindings.cpp`:
  wild cards, straight flushes and bomb sizes as the rules generate them). Finished seats
  are left out; pass candidates and tribute decisions are never labelled. The labelled
  candidates are the executed one plus the highest-probability others, `--can-beat-candidates`
  in total per decision (default 4, resumable). `can_beat_baseline` is the share of the
  majority class.

Both heads are stripped from snapshots and the Botzone export like the other auxiliary heads.
When adding heads on resume (`extend_actor`), grid actors remap Adam state for existing
parameters, including the grid and teaching head. New heads start with fresh optimizer
state. On other actors, additions must follow all existing parameters in registration order.

Cost: the can-beat labels are computed on the host, one copy of the picked candidates and
hidden hands per microbatch. On a 4-core cloud CPU the labels took about 11 ms per 1000
decisions (four candidates each); the GPU path, including learner CUDA graphs, has not been run.

### Branch learning (`--branch-points N`, with `--aux-heads ...,branch`)

`train/history_branch.py`, after the first version in
[docs/reports/borel2-exploration-2026-12-14.md](../docs/reports/borel2-exploration-2026-12-14.md).
The original matches are collected and trained exactly as before; a few learner decisions per
update are also played on from several candidates, and a separate head learns from those results.

1. **Points.** `BranchSampler` (on the collector) sees each step's learner Play rows with two or
   more candidates and their two best sampling probabilities (`HistoryActor.act(table_out=...)`).
   Hesitant rows (top two within `HESITANT_MARGIN` = 0.2) and confident rows (top at least
   `CONFIDENT_TOP` = 0.9) each keep a uniform reservoir sample over the update;
   `--branch-confident-share` (0.2) of the `--branch-points` are confident. A kept row copies its
   state with `VecEnv.row_state(row)` (a read-only engine accessor added for this). The sampler's
   generator is seeded by (seed, rank, update) and is separate from the rollout's.
2. **Candidates.** After collection and before learning, `train.rerun.SeatRerunner(prepare=False)`
   recomputes each point's probabilities with the reference forward. Candidates: the
   highest-scored, the executed one, then the most probable, up to `--branch-candidates` (4); with
   probability `RARE_PROBABILITY` = 0.25 the last place is a uniformly drawn candidate outside
   that list.
3. **Branches.** `SeatRerunner.expand`: each candidate is forced once, then all four seats play
   greedily with the point's models (learner with its collection weights, snapshot seats with
   theirs) to the end of the round. Label: the mover's team net levels minus those of the
   highest-scored candidate.
4. **Learning.** Labels live in `SequenceRolloutBuffer.branch_labels` by buffer row and move with
   rows carried in `next_iteration`. The `branch` head reads each labelled candidate's scorer input;
   `value(c) - value(top)` is fitted to the label by mean squared error with weight `--branch-coef`
   (0.05), ramped over `--branch-warmup-updates` (20) from the update branching started
   (`progress["branch_start_update"]`). Each labelled pair has equal weight across all microbatches
   and active ranks in an optimizer step. Ranks share the pair count in the same collective as the
   advantage statistics. Branch results never enter rewards, advantages, returns or
   PPO samples. With `--branch-coef 0` the branches are played and logged, and training is
   bit-identical to a run without them (`tests/test_history_branch.py`, single thread).

Metrics: `branch` in each line (points per kind, eligible and seen rows, branches, continuation
steps, labels, seconds, labelled rows held) and `branch_loss`, `branch_zero_loss` (predicting no
difference), `branch_pairs_per_row`, `branch_coefficient`. Refused: `tribute_policy=learned` and
`rollout_joint_learner` (the learner must have its own actor call). The branches use the reference
forward only (no KV cache, no merged inference). Offloaded CPU snapshots use the PyTorch router for
branches while merged collection keeps its configured GPU backend. DDP includes `branch.seconds`
in `global_update_seconds` and `global_update_decisions_per_sec`. On a 4-core cloud CPU the tiny
test model took about 0.6 to 1.1 s per
update for 5 points, 16 to 17 branches and about 1000 to 1200 continuation steps; not measured on
a GPU.

### Exploration schedule (`--entropy-floor` below 1)

`train/history_exploration.py`. The owner's decision: adjust how strongly training rewards trying
alternatives per decision, never the sampling law, so the stored `logp` still is the probability
of the executed draw and the PPO ratio does not depend on the weights. Everything is off by
default; with every weight 1 the loss is the global `--entropy` term exactly (the code keeps the
old expression when off; `tests/test_history_exploration.py` checks unit weights bit for bit).

- **By decision.** From the current policy's own probabilities, detached: a decision whose top
  probability is at most `--entropy-clear-low` (0.5) keeps weight 1; at `--entropy-clear-high`
  (0.9) or above it takes the floor; linear in between. The actor loss uses
  `-entropy * mean(weight * entropy(d))`; the logged `entropy` stays unweighted.
- **By stage.** The tightening scales with `progress["decisions"]` (the lineage's total; every
  process under DDP; saved in checkpoints, so a resume continues it): none before
  `--entropy-tighten-start` (200,000,000 decisions), full at `--entropy-tighten-end`
  (1,000,000,000). The live recipe collects 65,536 decisions per update, so these are about
  3,000 and 15,000 updates. `--entropy-floor` (in (0, 1], 1 = off) is the weight of a clear
  decision at full tightening.
- **By table.** `--solo-learner-share` puts the current model in one seat and snapshots in the
  other three for that share of new tables (`HistoryPopulation.solo_share`, a run setting, not
  population state). At 0 it draws nothing extra; with no snapshots the assignment is unchanged.
- **Periodic relaxation.** `--entropy-relax-period N` (0 = off; needs `--entropy-floor` below 1)
  cuts updates into windows of N; in window `k` the tables with
  `uniform(seed, rank, k, table) < --entropy-relax-share` (0.2) keep weight 1. A row's window is
  that of the update that collected it.

Metrics: `entropy_weighted`, `entropy_weight_mean`, `entropy_tightened_fraction` and
`entropy_stage` while weighting is on; `tables_assigned` and `solo_learner_table_share` while the
solo share is positive. `update_samples` already gives the trainable samples per update.

### Structured 16-slot critic (`--critic-rank-layers N`) and online calibration (`--critic-calibration`)

`train/history_critic.py` (Borel 2 component 6a, default off). `--critic-rank-layers N` (> 0,
fresh lineages only) replaces the flat MLP `HistoryCritic.tower` with `RankFieldCriticEncoder`:
the acting seat's observation and the three hidden hands (encoded losslessly as 6 binary card
planes) are split into 15 rank drawers (2..A, small joker, big joker) plus one global drawer
(which carries `critic_seat_identity` when enabled), processed by `N` pre-LN QK-normalized
16 x 16 Transformer layers reusing `RankFieldLayer`. Training-only: never enters actor inference,
caches, merged snapshots or Botzone exports. Recommended ~4.5M configuration:
`--critic-rank-layers 4 --critic-rank-width 256 --critic-rank-heads 8` (4,389,313 parameters
with `critic_seat_identity`, 4,387,777 without). Works with checkpoints, resume,
`scripts/make_slim.py`, `eval/q_offline.py` and `eval/exploration_audit.py critic`.

`--critic-calibration` (default off, resumable) compares the pre-update state value with
the acting team's realized net levels on completed Play rows. With VRPO the state value is the
mean of candidate Q values weighted by the stored behavior probabilities. MSE and signed error
are bucketed by own hand size (`20-27`, `10-19`, `4-9`, `1-3`) and aggregated across DDP ranks
in `HistoryDDPTrainer.extend_metrics`.

### Online VRPO / Q-boosting (`--vrpo`)

Borel 2 component 6b (default off, fresh lineages only). Adds a zero-initialised candidate
Q-head (`--vrpo-q-width`, default 256) to `HistoryCritic` (flat MLP or 16-slot structured), so
`Q(s, c) == V(s)` at initialisation; stores every learner row's full candidate probability table
during collection (`SequenceRolloutBuffer` `cand_probs`, carried across `next_iteration`); and
computes advantages and Q-critic regression targets via `SequenceRolloutBuffer.finalize_vrpo`
(reusing `train/q_boost.py`), chaining both teams' learner rows of each completed round in
chronological order with team sign flips. Leaves the existing GAE path (`finalize`) untouched.
Requires `--snapshot-greedy` and `--tribute-policy heuristic`, and refuses
`--rollout-joint-learner`. Logs `vrpo_q_v_abs_diff`.

## Source identity

`infra/history_artifacts.py` hashes every `.py`, `.cpp`, `.h`, `.sh` and
`CMakeLists.txt` under `train/`, `eval/`, `bench/`, `infra/`, `cpp/`, `python/`,
`tests/`, `oracle/` and `scripts/`, plus the root `CMakeLists.txt`,
`requirements-dev.txt` and `requirements-train.txt`. The hash is recorded in checkpoints
and evaluation outputs, so even a comment edit changes it. Resuming across a source
change needs `--allow-source-change`, and still requires a compatible engine digest and
the same token schema; `--allow-engine-change` lifts the engine requirement for edits
that leave game dynamics unchanged, and the checkpoint records that it was used. A source archive with `source-identity.json` refuses to run if
its files were edited.
