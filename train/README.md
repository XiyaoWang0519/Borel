# train/: module map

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

## Experimental rollout lanes

Both trainers default to one synchronous lane. Set `--rollout-lanes K` to
split the **process total** (`--num-envs` for history PPO, `--tables` for
Borel 3) evenly over K lanes of at most 128 tables. `--rollout-async-env`
alone selects two lanes. These switches change sampling groups and RNG
order, so they are excluded from the fixed-recipe launcher. The architecture,
legal candidate sets and public input boundary stay unchanged.

[AsyncVecEnv](common/async_env.py) visits banks in order with globally unique
table IDs. One process owns one actor, optimizer pair, snapshot table and
replay buffer. Each bank owns a native pool of `--num-threads` threads.
After enqueuing CUDA inference the collector submits the preceding bank's
choices before downloading the current choices. The last advance finishes
before learning. Decision uploads use pinned staging on CUDA. The bindings
release the GIL during native reset, pending and step. Never call into
the same bank concurrently or mutate choices until step returns. The 128-row limit alone cannot guarantee graph replay. Candidate,
slot and history limits still apply. Call `trainer.collector.close()` in
a finally block when using the Python API. The CLIs handle cleanup.

Borel 3 uses ordered prefetch of the existing Table objects so each table
stops at round end and retains its branch state. Its fast path also pins
decision uploads. For example, add `--tables 32 --fast --rollout-lanes 2`
to a fresh Borel 3 command. The saved run restores the lane count.

[run_pipeline](async_pipeline.py) takes two fresh trainers of the same
family and config, plus an update count. The producer owns ongoing games.
The learner receives detached public streams and the original behavior
log probabilities. A single future bounds collection to one update ahead.
The fresh batches use policy versions 0, 0, 1, 2, and so on. An unfinished
history trajectory can also contain older rows, as in synchronous PPO.
Publishing occurs only when both devices finish. This benchmark changes
policy lag and emits no resumable checkpoint. Paired branch gradients require
current behavior weights and are unavailable in this lagged benchmark.

### Two L40S benchmark

Run in Bash on an approved allocation with the engine built, `PY` pointing
to its Python interpreter and `OUT` a fresh node-local directory. Start
the eight-rank baseline with the site's CUDA MPS service available.
Each arm requests 65,536 decisions per update, 64 matches per full global
minibatch and at most four matches per backward pass. Short final batches,
match grouping and the number of completed learner rows can differ.
Candidate balancing requires the full minibatch to fit, so omit it in
all arms. The full Borel 2 network and all legal actions remain enabled.

```bash
export PYTHONPATH=python:oracle:. OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1
mapfile -t recipe < <("$PY" -c 'from scripts.velocity.borel2_run import RECIPE; print(*(v for v in RECIPE if v != "--balance-candidates"), sep="\n")')
base=("${recipe[@]}" --seed 629 --updates 8 --microbatch-matches 4 --rollout-host-bytes
      --rollout-grouped-graph --rollout-rank-graph --rollout-reserve-slots)
ddp=(--device cuda --spread-gpus --ddp-backend ipc --ddp-global-minibatch)
"$PY" -m train.history_ddp "${base[@]}" "${ddp[@]}" --world-size 8 --output "$OUT/ddp"
"$PY" -m train.history_ddp "${base[@]}" "${ddp[@]}" --world-size 2 --output "$OUT/lanes" \
  --rollout-lanes 4 --num-envs 512 --minibatch-matches 32
"$PY" -m train.async_pipeline "${base[@]}" --device cuda:1 --rollout-device cuda:0 \
  --output "$OUT/lag" --rollout-lanes 8 --num-envs 1024 --minibatch-matches 64
```

Compare end-to-end wall time and completed learner samples over the same
update count. Include pipeline fill, drain and weight publication. For
separate graph diagnostics add `--profile-collection` to a DDP run.
Synchronized profiling changes overlap and must be excluded from speed
measurements. GPU memory fit, replay coverage and throughput require a
device run.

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

## Experimental precision modes

Borel 2 and Borel 3 share [projection dispatch](common/precision.py) and
[tiled private attention](common/masked_attention.py). All three options
default to off. Borel 2 accepts e.g. `--resume-set amp_bf16=true`. Borel 3
accepts the same CLI switches on resume, including `--no-amp-bf16`.
The existing source and engine checks still apply. Checkpoints contain FP32
weights and optimizer state. Evaluation loads the ordinary FP32 modules.

- `--amp-bf16` uses BF16 operands on large projections (both widths at least
  192), including the structured critic, rank and grid projections, router
  and Borel 3 backbone. CUDA projects into FP32, CPU rounds the product to
  BF16 before returning FP32. Bias, residuals, normalization, scalar heads,
  policy reductions, losses and parameter gradients stay FP32. No global
  autocast. With the corresponding Borel 2 kernels enabled, the router,
  grouped projections and fused candidate hidden projection use BF16 inputs.
- `--fast-masked-attention` uses online softmax in CUDA Triton for supported
  private queries. It can run with FP32 or BF16 input products. Backward
  recomputes probabilities and sums key and value gradients with FP32 atomic
  adds, so replay is not bitwise deterministic. The Borel 2 decoder retains
  its learned relative bias and its gradient. Borel 3 uses Triton for ragged
  private move banks. Packed rollout uses native SDPA and packed projected
  learner chunks reuse dense moves and bias across layers. Public history uses
  native causal SDPA for live rounds and explicit masks for summaries. Summary
  recomputation restores the forward precision policy on autograd workers.
  The default CUDA gradient path keeps
  the math SDPA workaround for the October 14 failure.
- `--fp8-ffn` targets the candidate FFN and Borel 3 large FFNs on SM89+
  with E4M3 row scaling and FP32 straight-through gradients. The startup
  probe falls back to the selected projection mode on unsupported devices.
  Merged collection uses per-policy FFN calls and bypasses grouped graph
  replay for this mode. Narrow layers and final scalar heads remain FP32.

The trainer scopes these switches across collection and learning. For a
standalone model, call `precision.prepare(mode, actor, critic)` once and use
`with precision.scope(mode)` for both passes. Use the [GPU gate](../bench/README.md#precision-gate)
before considering a training run. Playing strength and speed require separate checks.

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
- `--early-exit` requires `--fast`. During mixed-depth collection each
  decision stops after its sampled number of cycles. Remaining rows gather
  their own public memories and indices into the original move list. All
  boards return to their initial order for one common readout, preserving
  the per-depth RNG calls. Fixed-depth play and PPO replay are unchanged.
- With `--fast --fast-learner`, each public token's attention keys and values
  are projected once per distinct layer for the current learner group. Reads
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
  At each new lead the labels use the original mover's perspective. Missing
  targets are masked. Branches never change PPO rewards or add PPO rows.
- The planning experiment uses `--depth 0 --feedback --plan-branches`.
  The collector reserves about half of its existing pair budget for cases
  where the greedy choices after one and four cycles differ. Both choices
  are fixed before play. The future head also learns the relative seat of
  the first finisher from unresolved endgames and preselected full rounds.
  Only those full pairs teach the margin. All branch work stays in training.
- Checkpoints use `borel3_ppo_v1`. The [scalar evaluator](../eval/borel3.py)
  loads only the actor for play. Legacy caches, merged snapshots, actor CUDA graphs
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
| `history_shared_router.py` | opt-in | Device-local storage for identical historical candidate projections or full snapshot stacks, separate current-policy slots and private per-rank layouts |
| [history_ppo.py](history_ppo.py) | prod | Session, collection and update lifecycle, checkpoint timing and the single-process CLI |
| [history_learner.py](history_learner.py) | prod | Value refresh, batch scheduling, prefetch, backward and gradient reduction hooks |
| [history_losses.py](history_losses.py) | prod | Policy clipping, entropy, response and auxiliary losses, critic supervision |
| [history_optimizer.py](history_optimizer.py) | prod | Adam construction, step placement, moment ownership and parameter mapping for added heads |
| [history_resume.py](history_resume.py) | prod | Checkpoint payload, effective configuration, identity checks and state restoration |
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
| `history_parallel_norm.py` | prod | Optional FP32 Q/K LayerNorm statistics and gradients for the learner. See [runtime controls](#parallel-layernorm-gradients) |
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

Each of these must compute the same function as `history_model.py` (some differ only in
floating-point summation order). Background: [docs/topics/speed.md](../docs/topics/speed.md).

| File | Status | What it is |
|---|---|---|
| `history_inference.py` | prod | **"cache" 2**, batched KV (attention key/value) cache: one set of tensors per policy and match. Base class of 3; also used by `eval.batched` and search |
| `history_paged_cache.py` | prod | **"cache" 3**, the same computation stored in pages of one shared pool (`--rollout-paged-cache`). With `--rollout-decoder-kv-cache` (learner) or `--rollout-snapshot-decoder-kv-cache` (snapshot seats) the pages also hold each private-decoder layer's projected key/value, written once per token instead of re-projected at every decision |
| `history_paged_attention.py` | prod | Backend choice for attention read straight from the pages (`--rollout-triton-paged-attention`) |
| `history_paged_attention_kernel.py` | prod | Triton IEEE FP32 paged attention (CUDA only). At depth 128, devices with less than 72 KiB shared memory per block use 32 keys per tile. All Borel 2 calls use the original 64-key tiles |
| `history_learner_graphs.py` | opt-in | CUDA graph replay for the learner's rank encoder, causal public stream and round summarizer. Larger inputs run the original modules. Each backward completes before the next replay |
| `history_grouped_graph.py` | prod | `--rollout-grouped-graph` replays merged grid and router calls on CUDA. See [bounds and fallback](#merged-grid-and-router-graph) |
| `history_rank_graph.py` | prod | `--rollout-rank-graph` replays the merged private rank reader. See [bounds and fallback](#merged-grid-and-router-graph) |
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

On resume, explicit `--snapshot-probability` and `--gae-lambda` (each in [0, 1])
change seat sampling and advantage estimation. The Borel 2 launcher also accepts
`--set snapshot_probability=0.25 --set gae_lambda=0.90`. Omitted flags inherit
the saved values. For `--actor-epochs` and `--critic-epochs`, zero uses the
shared `epochs` count. Changes appear in `config_changes` at the resume update.
Extra critic epochs require unshared Adam state.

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
   | Round summaries, `round_summary_tokens > 0` (all of the above) | Implemented in the reference forward, `BatchedHistoryCache`, `PagedHistoryCache` (page span, decoder K/V pages), learner prefill, the merged snapshot encoder and its decoder K/V, the collector and the learner. The DanLM `SlabHistoryCache` serves round 0 only. The NumPy player requires a decoder actor. The forked search cache rejects round summaries |
   | Rank field frontend, `private_rank_layers > 0` | The reference model and the merged snapshot head (`rk.*` / `rr.*` stacked tensors, each layer's two attention bias tables pre-assembled per round level when a slot is written; `rank_field_stacked`). NumPy Botzone supports the rank frontend on decoder actors, including candidate rank readout with the router. `tests/test_history_rank_encoder.py` checks export |
   | `eval/botzone/numpy_actor.py` | Pure NumPy actor for Botzone. `validate_architecture` rejects the Borel 2 belief grid and Borel 3 at export and load. For a supported extension, check `POLICY_PREFIXES` in `eval/botzone/export.py` and add parity coverage in `tests/test_botzone.py` |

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
[docs/reports/route-a-round-summary-plan-2026-12-06.md](../docs/reports/route-a-round-summary-plan-2026-12-06.md).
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
and preserves old checkpoints. The forked search cache rejects summaries. The NumPy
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
Learner graphs cover the existing encoders. NumPy Botzone export still
rejects grid actors.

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

### Frozen Q control variates and snapshot labels

For a fresh lineage, add `--q-cv --snapshot-greedy --critic-rank-layers 4`
to a full-action heuristic-tribute run. Teaching and joint learner rollout
work with this option. The V network, targets and two-seat GAE stay in place.
The Q residual reads the detached pooled critic state and the complete
action plus remaining-hand features. It starts at zero, regresses executed
actions on the original GAE returns, and has separate gradient clipping.
The actor and public caches never see Q inputs or private labels.

[`q_control_variate.py`](q_control_variate.py) freezes predictions from the
previous completed update before any minibatch (`--q-cv-frozen-lag 1`, the
only supported lag). It centers Q over every legal action using the stored
learner distribution. Greedy seats contribute zero. Each team's future
trace decays only when that team acts. `--q-cv-alpha-future` defaults to 1.
`--q-cv-auto-alpha` applies the previous update's pooled covariance estimate
clipped to [0, 1], initially zero, saved in progress. Metrics distinguish
`q_cv_alpha` applied now from `q_cv_optimal_alpha` estimated now.
`--q-cv-alpha-current` adds a separate unclipped score control, default 0.
Zero conditional expectation concerns raw on-policy controls. Batch
normalization, clipping and repeated PPO epochs do not preserve a general
unbiased policy-gradient guarantee.

`--snapshot-static-aux` replays snapshot Play observations against their
original public prefixes in a separate buffer. Only enabled belief and
rank_count heads receive their hidden-hand labels. The loss multiplier is
the scheduled auxiliary coefficient times `--snapshot-static-aux-weight`
(default 1, set to 0 for an isolation check). These rows never enter PPO,
value targets or next-event, response and lead supervision.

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

## Reusing the CUDA allocator cache

`--rollout-adaptive-trim` (resume with `--resume-set rollout_adaptive_trim=true`)
checks device-wide free memory at the two existing allocator boundaries
after collection and learning. With more than 20% free it keeps reusable
blocks. Otherwise it runs the ordinary trim. Enable this only with trimming
active, either explicitly or through merged inference. It defaults to off.
Each `cuda_trim` record includes the device capacity and free bytes observed
before the decision and whether reclamation was skipped. Another rank on
the same device can affect these readings. The check cannot guarantee
headroom for a future update. Monitor the peak with a full population and
test recovery before extending a run. The option never releases live pages,
changes optimizer state or evicts a policy.

`--ddp-coordinated-trim` optionally coordinates the after-learning decision
across IPC ranks sharing a GPU. It requires `--rollout-adaptive-trim`.
After synchronizing the learner, ranks exchange free, total and idle bytes
over Gloo. At or below 20% free on any peer, the rank with the most idle
bytes on that device releases unused blocks first. If the measured free
space still does not exceed 20%, its peers release theirs too. The record
adds `first_rank`, `free_after_first` and `fallback`. This has a collective
cost even when no release is needed. Single-process jobs, one IPC rank
per device, the host gradient backend and the after-collection decision
keep the ordinary adaptive behavior. Both options default to off.

## Packing binary decisions on the host

`--rollout-host-bytes` (resume with `--resume-set rollout_host_bytes=true`)
converts the engine's binary observation and legal action arrays to the
existing byte storage format once, before gathering rows for inference and
learning. The default defers conversion to the two gathers. Each destination
owns its storage. Action order, all suits, the FP32 network inputs and the
separate critic-only hidden counts are unchanged. This option also packs
rows with no policy decision, so measure the net effect on actual deals.

## Compact public context indices

`--rollout-summary-graph` optionally replays the two-layer public round
summarizer on CUDA. It preserves the span of model identities and the number
of rounds per identity. Only masked time positions are padded, from 65–128
positions including BOS up to 128. Each new shape is checked bitwise against
eager evaluation on its first call. A difference disables replay for that
shape. All shapes share one caller stream and graph memory pool. The limit
is 32 graphs per stack, 16 slots, 4 entries per slot and 32 total padded
entries per call. Larger, gradient-enabled and off-stream calls use eager
evaluation. A table resize discards the graphs. The flag defaults to off
and is also available as `--resume-set rollout_summary_graph=true`.

`--rollout-summary-pages` adds direct public page reads and writes to
that graph option on NVIDIA SM89+ with Triton.
It needs the snapshot decoder cache, three decoder layers, a 128-wide
grid and the standard 64-token pages. Only 65–192 positions are eligible,
in two width buckets of 128 and 192. Each bucket holds at most 48 graphs.
The implementation restricts the slot span, entries per slot and actual
length to the tested layouts. With one slot, padding across 1,440 rows
of the cross-attention projection can change the FP32 result and is
excluded. On a new shape the ordinary calculation at the actual event
length supplies all writes. An asynchronous bit check compares every
active summary, decoder and grid projection before enabling direct writes.
Only one stream may use a graph. In-place slot updates remain visible,
table relocation drops the graphs and pool growth never invalidates a
captured pointer. The default is off. Resume with
`--resume-set rollout_summary_pages=true` and the preceding graph option.

`--rollout-compact-context` (resume with `--resume-set rollout_compact_context=true`)
is off by default. With Triton paged attention, four summary tokens and
sixteen summary slots, the retained summaries fit on a single 64-token page.
Upload the current round number, length and public page ids per stream. A CUDA
kernel expands the indices for the initial token, chronological summaries,
current events and zero padding. Each call uses the current page assignment.
Contexts over 1,024 positions and pools with other page sizes use the host path.
The switch affects neither the page contents nor the learner.

## Adaptive learner microbatches

With a positive candidate budget, `--microbatch-adaptive` keeps normal
whole-match packing up to `--microbatch-matches` (eight in the Borel 2 recipe).
A match exceeding the budget splits between decisions. A single decision
always keeps all actions and can exceed the budget. This bounds candidate
counts, not total CUDA memory. Prefetch uses the same partition.
The local minibatch retains its auxiliary loss denominators for play rows,
unseen cards, active hands, labelled candidate-seat pairs and public tokens.
Only the chunk containing a split match's longest prefix trains its next-token
head. This can change gradients versus older chunk-local averaging.

## Ordered IPC sums

`--ddp-fused-local-sum` (resume with `--resume-set ddp_fused_local_sum=true`)
is off by default. With the IPC backend, each device leader can sum the
local FP32 gradient vectors directly into its accumulator in a single pass.
Two ranks use an out-of-place addition. Three or four use Triton. The order
of additions, the active-rank count, both process barriers and the inter-GPU
NCCL step stay the same. Other group sizes keep the ordinary local sum.
The flag has no effect on single-process training or the Gloo backend.

`--ddp-overlap-router` (resume with `--resume-set ddp_overlap_router=true`)
is a separate experiment for IPC on one or two GPUs, with the four-round
384-wide FP32 router. It does not enable the padded learner graphs.
On the final microbatch, temporary post-accumulation hooks wait for every
router parameter to receive its final contribution. A worker reduces that
interval while the main stream finishes backward. Missing or off-stream
contributions defer publication until backward finishes. Every rank participates in both sums in the same order,
including padding ranks. The count is carried once in the second sum. Both
sums finish before the normal per-rank division, clipping and Adam step.
`router_reductions` counts early, deferred and padding cases cumulatively
since process start. Single-process and Gloo jobs do not use overlap.

With `--learner-adam-graph --ddp-shared-adam`, training on multiple IPC ranks
per GPU first performs one ordinary paired optimizer step per learning
interval. Before the next step it checks the FP32 bits of the parameters,
Adam moments and counters against the local leader. It then shares their
storage only until learning ends. Each rank still reduces and clips its own
averaged gradient and checks for nonfinite norms. A device leader performs
the paired step and synchronizes before any peer can read those parameters
again. The original per-process storage is restored before a new collection
or checkpoint. A mismatch aborts the job. Optimizer hooks during sharing,
nonstandard state and changing optimizer settings are unsupported.
Use `--resume-set learner_adam_graph=true --resume-set ddp_shared_adam=true`
on resume. Sharing is off by default and inactive with Gloo, a single
process, or any GPU with only one rank. Do not combine it with
`learner_cuda_graphs`, whose persistent captures require fixed model storage.
The per-rank Adam counters distinguish
local eager calls, graph replays and steps received from another rank.

## Sharing frozen candidate weights

`--ddp-shared-router` is an independent storage option for IPC with multiple
ranks per GPU. It needs the joint grouped FP32 router and
`--rollout-router-columns`. A frozen CPU actor is verified against its saved
weight digest before reuse. Ranks on the same device share the 52 projection
matrices of each matching snapshot. Each process has its own current-policy
position, local slot map, biases, observations and public caches. The logical
slot and candidate order is unchanged. Changing the device allocation drops
the captures that reference it. One process or any device with a single
rank leaves the collector in its regular mode.

`--ddp-shared-snapshots` extends sharing to the entire frozen stack, including
the public encoder, summarizer, packed decoder queries, rank biases, grid and
action tower. It also requires `--batch-snapshot-encoder`. Each rank builds
its own layout using physical slots keyed by identity and SHA-256. Learner
positions are rank-exclusive. All writes finish before collection, and all
readers release their spans and graphs before a resize. Parameter and buffer
versions are checked during reuse. KV pools and assignments remain local.

The device leader exports one flat FP32 CUDA allocation per local peer
at initialization or growth. Each stacked tensor starts on a 256-byte
boundary. The full Borel 2 recipe has 599 views, or 605 with decoder graph
queries. Frozen slots have one designated writer per device. A new identity
requires digest verification and a slot upload, and eviction alone requires
neither a new handle nor a full reload. Copies request nonblocking transfer
and all ranks synchronize before reading. Pageable CPU memory may still
stall transfers. To diagnose startup, inspect the latest preparation times
in `snapshot_heads`: `shared_check_seconds` (local signatures and new
digests), `shared_plan_seconds` (device fence, exchange and planning),
`shared_allocate_seconds` (growth including IPC), `shared_write_seconds`
(packing, uploads and device fence) and `shared_wait_seconds` (final barrier).
These exclude subsequent collector slot lookups.

The ordinary per-process `snapshot_heads.bytes` count excludes the shared
allocation. Count `snapshot_heads.shared_matrix_bytes` once per GPU. The
corresponding capacity includes reserved learner positions and unused
headroom. This optional cache is rebuilt after a restart.

`--rollout-reserve-slots` (resume with `--resume-set rollout_reserve_slots=true`)
sets a storage floor of 24 positions for the local stacked tables and, if
enabled, the shared projections. It requires the grouped graph and defaults
to off. It spends device memory early to reduce table moves and graph
recaptures as snapshots appear after a restart. The first slot write still
allocates the tables. They can grow beyond 24 and shrink back to that floor.
The setting does not create population members, change their selection, or
keep retired slots live. Check device headroom with all ranks active.

## Periodic checkpoint copies

The opt-in `--checkpoint-copy` (or `--resume-set checkpoint_copy=true`) serializes
the periodic save once. Rank zero first publishes `latest.pt`, then streams
those same bytes into the numbered checkpoint. Each file has its own storage,
file sync, atomic rename and directory sync. If the second write fails the
trainer reports the error and the complete latest file remains usable.
Both files represent one instant, including the elapsed time in the payload.
Final saves, cadence, optimizer state and multi-rank barriers are unchanged.
Budget disk space for both copies and always stage both to persistent storage.

With `--checkpoint-copy --checkpoint-overlap`, the writer rank takes a private
CPU snapshot at the same boundary and writes both files in one background
thread. The next update can run while the files are published. Its end waits
for completion and propagates write errors. The writer also drains on stop,
exception and normal exit before the final synchronous save. Keep enough host
memory for one staged checkpoint plus both training and serialization buffers.
Resume with `--resume-set checkpoint_overlap=false` to return to synchronous
copies. Old checkpoints default to synchronous saves. The periodic file may
appear during the following update. Include one more interval after that
update or time through the final save when comparing cost.

## Candidate feedback

`--candidate-tiled-feedback` (resume with `--resume-set candidate_tiled_feedback=true`)
splits the feedback queries into disjoint groups of 16. The original sorted
owner array identifies overflow blocks without a new sort, CPU synchronization
or any change to candidate order. Each candidate still attends to all eight
slots. Only the query axis is split. Backward retains its original reduction
order. Requires grouped Triton inference, FP32 weights, eight heads, eight slots
and width 384. The switch is off by default. It applies to the learner,
live grouped collection and replay of the merged graph.

`--candidate-split-report` (resume with `--resume-set candidate_split_report=true`)
parallelizes the opposite direction. The Velocity `l40s-tf32-fast` preset
enables this option. At actor setup `require_gate_stack` requires NVIDIA CUDA
compute capability 8.9 or newer and Triton. T4 remains ineligible. This check
does not establish numerical parity or successful compilation on a new stack.
The formal job wrapper retains its own device and library checks.
Each 64-candidate tile computes scores independently. One-tile decisions
finish in the same kernel. Longer decisions update the running maximum,
denominator and value sum in their original order. The final offset bounds
the live owner array on graph replay, including a shorter batch following
a longer batch. No new information or parameters enter the router. The
temporary score and maximum arrays occupy at most 48.75 MiB per call.
The option defaults to off and requires the same router geometry and
grouped inference as tiled feedback. More than 1,024 decisions, more than
131,072 candidates and unrecognized layouts use ordinary report attention.
The backward implementation is independent of this choice.

`--learner-candidate-partials` (resume with `--resume-set learner_candidate_partials=true`)
splits backward in both directions of the router. Independent candidates
write their gradients and the coefficients needed by the shared board.
The board reduction consumes the original blocks of 64 in order, including
the last partial block. It requires the same FP32 Triton dimensions and is
independent of tiled feedback and merged collection. Scratch storage per
backward call is at most 64 MiB. Above 131,072 candidates the original
backward processes the entire batch. Inference is unchanged. Default off.

## Borel 2 CUDA graph memory

Each history collector owns one lazy [GraphPool](history_graph_pool.py).
Its snapshot table and the optimizer wrappers in each `learn()` share one
capture stream and one scratch pool across all live buckets. Capture waits
for the caller and the caller waits for capture. Only the original thread
and caller stream can replay. Other calls fall back to eager. Standalone
wrappers have their own pool. After the last graph dies the next capture
gets a new pool handle. Separate trainers, ranks, compiled learner blocks
and forward/backward graphs remain independent.

No tensor allocated during capture carries data between replays. Staging
buffers, weights and page storage are allocated before capture.

* Public append writes directly into the current page table's storage. At
  round boundaries the summarizer writes into fixed buffers per width.
  Ordinary summaries select fresh rows. The paged path checks or scatters
  the summary and both projections before the next wave reuses those
  buffers. Only the host verdict and event survive the check.
* Rank can run before or after public encoding. It copies both results to
  fixed buffers and clones the live rows. Decoder reads the public pages
  and scatters its staged state into a fresh tensor. Grouped scoring copies
  these inputs and uses one bias and product buffer across both capacities.
  The real-row sum and bias addition produce fresh logits before sampling.
* After collection and gradient reduction, clipping updates fixed views or
  staged gradients and packs diagnostics outside scratch. The host checks
  the norms before fused Adam updates existing parameters, moments and
  counters in place. The first optimizer step initializes state eagerly.

The [pool tests](../tests/test_history_graph_pool.py) poison simulated scratch
on CPU. The CUDA case interleaves public work between decoder and scoring,
checks bit patterns against eager and independent captures, and compares
live reserved bytes after cache trimming. Measure peak reservation and
decisions per second separately on the target training configuration.

## Merged grid and router graph

`--rollout-router-columns` (resume with `--resume-set rollout_router_columns=true`)
packs the common 384-wide router matrices with adjacent output columns in
the stacked inference copy. A slot rewrite transposes the storage once.
The grouped Triton kernel already accepts explicit strides. The parameter
shapes, total weight bytes, optimizer and checkpoint format stay the same.
The switch applies to both ordinary grouped calls and CUDA replay. It requires
FP32 grouped inference with eight slots and eight heads, and defaults
to off. Non-grouped inference cannot use a stack packed this way.

For an eight-slot, 384-wide FP32 grouped router,
`--rollout-grouped-tiles` selects 128-row candidate blocks inside the router
and wider columns for large board projections. The action tower retains
its original 64-row blocks. The same per-slot boundaries apply
both inside and outside graph capture. This switch changes neither the
learner nor the order and contents of the candidate rows.

`--rollout-append-graph` applies only to compact public-history appends on
CUDA. It requires FP32 weights, the grouped snapshot encoder, Triton paged
attention and cached public projections for the decoder and grid. Page
assignment, round boundaries and summary writes stay outside the graph. A
fresh page map and new event rows drive each replay. Only live destinations
can be written. Page 0 stays untouched. A new pool allocation or weight
table requires a new capture. Ordinary appends handle oversize calls
(over 640 events, 160 streams, 64 new events per stream, a 256-position
span or 32 consecutive slot groups) and all noncompact calls.

`--rollout-decoder-graph` packs each layer's query and three relative
projections on a slot write. Each replay reads the current private state,
seat, round and prefix, along with indices into the existing public page
pool. It writes no public cache. Only the standard three-layer, four-query,
FP32 Borel 2 decoder and 1024/2048 residual trunk are eligible. The
ordinary decoder handles one-slot calls, layouts below 96 or above 128
decisions, fewer than 40 rows per padded slot, over 32 slots, shared streams
and contexts over 160 positions. Page-pool or parameter reallocation requires
new capture. Check `snapshot_heads.decoder_graph_replays` to verify coverage.

The separate `--rollout-rank-graph` option packs the 16 tokens of each
private hand into the real row order for the four-layer, 192-wide, eight-head
Borel 2 rank encoder. It requires `--rollout-grouped-router`, 1,024 private
outputs and FP32 weights. Dense and heavily padded calls use separate CUDA
graphs. Both read the live weight table, refresh every row and clear private
scratch after returning real outputs. A resize or invalidation discards both
graphs. Calls outside 96–128 rows or over 32 groups fall back. The dense
graph additionally requires at most 12 slots, at least 48 rows per padded
slot and at least 256 padded rows. No limits are placed on the legal actions.
The `snapshot_heads` counters include attempts, captures and replays.

`--rollout-early-ranks` (resume with `--resume-set rollout_early_ranks=true`)
requires the rank graph, merged public encoder and cached decoder and grid
projections. It queues the hand reader for this decision on the same stream
before the host prepares the public pages. The public encoder takes only its
original cache and stream inputs. The decoder still waits for both results.
The order applies to fallback hand reads as well. Slot selection, random
draws, policy version and cache lifetimes are unchanged. This option is off
by default.

`--rollout-grouped-graph` (resume with `--resume-set rollout_grouped_graph=true`)
captures the merged grid and the four candidate rounds on CUDA. Use FP32 weights,
`--rollout-grouped-router`, a private decoder and grid width at most 128.
The graph reads the same stacked weights as the ordinary grouped call. It
is released before any resize or invalidation. Each replay refreshes the
projection tiles, candidate spans, private inputs and public history. Only
the real logits go to the ordinary segmented softmax and sampler.

Each graph retains its real decision count to preserve board attention
geometry. It writes the final FP32 score products and bias separately.
Only the real candidate rows enter the final sum, since padding can change
the reduction order on small hands. The products are cleared after use.
Up to 16 decision counts share the collector's pool on one replay stream.
Larger or unsupported layouts take the complete ordinary grouped path. This
includes more than 128 rows, 8,192 candidates, 256 history positions or 32
groups, and shared or reordered streams. These are capture capacities, never
model limits. The `snapshot_heads` metrics count attempts, successful replays
and graph captures cumulatively, including across weight table resizes.
The graph reserves device memory per process. Verify peak use with a mature
opponent pool before increasing ranks per GPU. The switch defaults to off.

With `--rollout-short-graph`, calls with up to 5,120 candidates across the
batch can use eight additional captures indexed by the exact decision count.
They share input storage, the graph pool and the serial caller stream with
the regular graphs. Once the short cache fills, new shapes follow the regular
path. Check `short_graph_captures` and `short_graph_replays` in
`snapshot_heads` for use. Both are subsets of the corresponding graph totals.
The option requires `--rollout-grouped-graph` and defaults to off.

`--rollout-fused-readout` gathers each action's five rank vectors directly
into a 384-wide FP32 sum. The rank counts, indices, weights, mask, normalization
and gate stay unchanged. This option applies only to the merged CUDA graph.
It defaults to off. Each new graph checks the full readout bitwise on the
warmup input before capture. A mismatch selects the original gather and sum
for that graph. Monitor `readout_checks`, `readout_rejected` and
`readout_replays` in `snapshot_heads`. The learner keeps its embedding bag.

Two independent experiments apply only during merged graph inference.
Both default to off and support `--resume-set`.

- `--rollout-live-norm` checks the last candidate offset on device. A
  LayerNorm program beyond the current batch returns immediately. The
  partial final block still does the same per-vector arithmetic.
- `--rollout-fused-residual` keeps the residual and channel gate inside
  the two final candidate projections of each discussion round. One
  matrix tile always belongs to one policy. Bias and gate use the
  logical policy slot even when the weight matrix is shared. This avoids
  expanding all four gates over every padded candidate. The two branches
  of CUDA `lerp` retain their separate FP32 rounding. This path requires
  four 384-wide rounds on NVIDIA SM89+ with Triton. The separate
  `--learner-candidate-gate` controls PPO.

Switching either option invalidates existing router captures. Oversize
layouts still use the ordinary grouped path with every legal candidate.

## Seat review launch settings

`--grid-review-shared` (resume with `--resume-set grid_review_shared=true`)
computes the eight width-128 query-key scores once per block of 16 public
events within one decision. Four independent masked softmax reductions keep
the start token and the acting seat's relative position in each readout.
The four-warp forward uses IEEE FP32 in the learner, ordinary rollout and
merged actor, including captured graphs. It shares no state between
decisions or discussion rounds. The original and partials backward passes
use the same saved normalizers as before. This option defaults to off and
requires the width-128 Triton review path.

`--grid-review-four-warps` (resume with `--resume-set grid_review_four_warps=true`)
selects four warps instead of eight per Triton program for width-128 grid
reviews, including the merged snapshot path and learner backward pass. It
requires `--candidate-router-triton` and enabled grid reviews. The query and
history tile sizes, ordered context reductions, seat masks and public cache
stay unchanged. The option defaults to off. Run `tests/test_history_grid_kernels.py`
on the target CUDA stack to check both cached reads and gradient parity.

`--learner-review-partials` (resume with `--resume-set learner_review_partials=true`)
is an independent opt-in backward pass for the same review shapes. It saves
the score and value derivatives while computing the query gradient, then
sums the contributions in original decision order for each public context.
There are no atomics. An invocation requiring more than 64 MiB of temporary
FP32 storage takes the existing path that recomputes the derivatives.
Collection, grid initialization and the public cache are unaffected.

`--learner-grid-init-partials` (`--resume-set learner_grid_init_partials=true`)
uses a similar split in the initial eight history reads. This path retains
probabilities and score gradients, then computes the value gradient inside
the ordered reduction. It has the same 64 MiB scratch limit and no effect on
collection. Neither option adds fields to a public cache or model weights.

## Fused Adam replay

The separate `--learner-clip-graph` switch (resume with
`--resume-set learner_clip_graph=true`) captures the existing FP32 clipping
calls and encoder diagnostics after one warm-up step. IPC gradients retain
their original views. Other gradients are staged once and can feed Adam
replay directly. A changed gradient mask, missing network or replaced IPC
view uses ordinary clipping for that step. Check `clip_graph_counts`. Both
the host check for finite gradients and the optimizer run outside this graph.

`--learner-adam-graph` (resume with `--resume-set learner_adam_graph=true`)
requires `--fused-adam` on CUDA with FP32 parameters. After the first real step of
each update, capture both optimizer calls once on a side stream. Each replay
follows the usual reduction, clipping, statistics read and finite check.
Optimizer state, step counters and parameters stay at stable addresses from
capture to last replay. With device sharing the switch to IPC storage
precedes capture.
The shared GPU reducer supplies fixed gradient views. Other trainers copy into
private inputs, costing up to one extra gradient buffer. Changes to the set of
active gradients, parameter groups or attached optimizer hooks force eager steps.
Inspect `adam_graph_counts` in the metrics. The graph lives only inside one
`learn()` and assumes the trainer owns optimizer and tensor storage throughout
that call. No graph state is serialized. This switch is independent of learner
forward/backward graphs and defaults to off.

## Learner input prefetch

`--learner-reuse-labels` (resume with `--resume-set learner_reuse_labels=true`)
computes each completed Play row's opponent response and next trick leader
once per update. Subsequent epochs gather those two integer targets in their
own shuffled order. The learner drops the tables before returning from
`learn()`, including on error. They never enter collection, public history
caches, checkpoints or actor features. The switch is off by default.

`--learner-prefetch` (resume with `--resume-set learner_prefetch=true`) packs
the first chunk of the next local minibatch immediately after submitting
backward. With `GUANZERO_PINNED_UPLOAD=1` host preparation can overlap queued
GPU work. The transfer stays on the learner stream. This uses a single
additional packed input, never retains it across epochs or updates, and
skips padding on ranks without local rows. Inputs contain only finalized
rollout data and labels. Both networks, their targets, global moments, clipping
and optimizer steps keep their original order. The option defaults to off.

## Small attention products

`--learner-small-attention` is off by default. Resume with
`--resume-set learner_small_attention=true`. The kernels read the strided V
view of the projection and write token-major output directly. There are
separate accumulation orders for the two forward products and their four
derivatives. Bias assembly, scaling and softmax stay in PyTorch.

The implementation requires NVIDIA SM89+, Triton and IEEE FP32. It replaces
matrix products whose native path can use TF32. Batches outside
128–512 decisions, unrecognized shapes or layouts, and inference without
gradients use the ordinary products. Preserve the stack guard when changing
libraries or kernels. Recheck the forward pass, all gradients and the
optimizer on the deployment hardware before enabling it in a new recipe.

## Candidate residual and gate

`--learner-candidate-gate` combines the candidate FFN residual addition and
the channel gate, saving the rounded difference for the backward pass.
The per-channel weight gradient still uses the PyTorch reduction. This
first-order training option defaults to off. Resume experiments can use
`--resume-set learner_candidate_gate=true`. The implementation requires
NVIDIA SM89+, Triton and a 384-wide FP32 router. TF32 matmuls are allowed.
It applies to contiguous candidate tensors with at least 4,096 rows.
Strided upstream gradients use PyTorch products to preserve the reduction
order. Other layouts, small batches, inference and the board use ordinary operations.

## Candidate feed-forward activations and gradients

The fused projections and grouped rollout graphs follow the CUDA matmul
setting. Changing precision invalidates captured graphs. With `--tf32`,
Triton rounds both projection operands to TF32 and accumulates in FP32.
IEEE remains the default. Recheck numerical agreement on the target GPU.

`--learner-hidden-grad` fuses the FP32 multiplication by the second
weight matrix during backpropagation with the derivative of the in-place
LeakyReLU. Each candidate saves one write and one read of 1,536 floats.
The forward uses PyTorch by default. The independent option
`--learner-hidden-forward` fuses the first projection with the bias and
LeakyReLU, avoiding another temporary of the same size. Both options
keep the second projection, parameter gradients and first input gradient
in PyTorch.
Both first-order options are off by default. They require the same device
and Triton support as the gate, width 384 and a negative slope of 0.01. Use
`--resume-set learner_hidden_grad=true` and/or
`--resume-set learner_hidden_forward=true` for a controlled comparison.

The kernels handle 8,192 to 32,768 rows of contiguous learner inputs
with 16-byte alignment. On L40S, cuBLAS can accumulate shorter matrices
in a different order, including batches of 6,544 legal actions.
Strided and misaligned gradients fall back to PyTorch, as do small or unusually
large inputs, per-module hooks, frozen parameters, evaluation and sampling.
The board and merged snapshots keep their existing implementations.

## Parallel LayerNorm gradients

`--learner-head-stats` and `--learner-head-grad` are independent, off by
default and limited to the learner's rank encoders and candidate rounds.
Use `--resume-set learner_head_stats=true` or `--resume-set learner_head_grad=true`.
They select the Welford forward and the input gradient respectively for
aligned FP32 heads of width 16, 24, 32 or 48, with 8,192 to 4,194,304 rows.
Both follow the vector grouping of [PyTorch 2.11 CUDA](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L124-L277)
and its [aligned input gradient](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L433-L542).
Both use FP32 elementwise operations and reductions even when CUDA matmuls
allow TF32. The statistics path saves contiguous Q/K inputs for backward. Check peak
memory before increasing the number of ranks. Inference keeps native LayerNorm.

`--learner-parallel-norm` is an opt-in training implementation switch. For a
full checkpoint, use `--resume-set learner_parallel_norm=true`. The default is
off and absent from legacy configuration records. The rank encoders of both
networks and the actor's candidate rounds keep the selected forward pass and
input gradient. For 8,192 through 65,536 narrow heads (width 16, 24, 32 or
48), the affine gradients use parallel FP32 reductions in Triton. These match
the ordering of [PyTorch 2.11 CUDA](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L897-L962)
for these shapes. Run `tests/test_history_parallel_norm.py` when changing the
GPU stack. The training operation supports first-order gradients. It is
installed before optional learner graph capture. Other shapes, no-grad
inference, snapshot evaluation and exported players use the original paths.

## Opt-in optimizer and learning experiments

Both trainer CLIs accept these cold-start options. Defaults leave the saved
configuration unchanged. The checkpoint owns the optimizer and schedule on
resume. Borel 2 still starts fresh tables on resume.

- `--optimizer muon` selects [hybrid Muon/Adam](common/muon.py) for hidden
  linear projections. Other parameters retain Adam. `--muon-lr 0` inherits
  each optimizer's Adam rate. The polar update uses a factor of
  `0.2 * sqrt(max(rows, columns))`. Defaults are `--muon-momentum 0.95`,
  `--muon-ns-steps 5` and `--muon-weight-decay 0`. Muon needs eager optimizer
  steps and an unchanged partition on resume.
- `--actor-epochs` and `--critic-epochs` each inherit `--epochs` at zero.
  Borel 2 reuses the final joint minibatch order and fixed returns for
  additional critic passes. Borel 3 refreshes returns as in its usual epochs.
  `--critic-replay-updates K` adds one value step per previous update, oldest
  first, after the current passes. [Replay](common/critic_updates.py) retains
  only completed CPU rows and starts empty on resume. The critic affects
  later advantages. No old policy rows enter PPO. Borel 2 critic-only steps
  require a state-value critic and unshared optimizer state. They reduce only
  value-network gradients via Gloo, including with IPC for joint steps.
  With Q-CV the separate Q head learns during joint steps only. Extra value
  passes and replay leave its parameters and Adam moments untouched.
- `--paired-branch-points B` adds [paired policy gradients](paired_branch.py)
  at the first B learner choices with at most 40 cards left per rank.
  Selection precedes sampling and never replaces earlier roots. Borel 2 may
  extend the collection to finish selected rounds with the same weights.
  Borel 3 keeps the original root depth and resamples later random depths.
  The second trajectory uses a separate random stream. Both draws may agree.
  The loss is summed over roots and divided by the fixed budget, once before
  the first policy step. Unbiasedness applies to the score estimate at each
  selected root under the collecting policy, before clipping. PPO and the
  choice of endgames still determine the overall training objective.
  `paired_branch_seconds` includes selection, extra settlement and the paired
  backward. `paired_branch_var_ratio` compares sample variances across roots
  for the first legal logit's gradient against one-draw REINFORCE. It is null
  when the denominator vanishes. This projection can be noisy at low budgets.

## Learner fusion and compilation

Both switches are off by default. Use either or both with the history trainer,
the Velocity Borel 2 launcher or Borel 3 PPO. History resume accepts
`--resume-set fused_layer_norm=true --resume-set compile_learner=true` and
the same keys with `false`. Borel 3 and the Velocity launcher also accept
`--no-fused-layer-norm` and `--no-compile-learner`. The normal source checks
still apply. Neither switch changes model fields, optimizer parameters, legal
lists or inference. Disable learner CUDA graph replay and FP8 FFNs. Fused
LayerNorm requires FP32 or TF32. Compilation alone also accepts `--amp-bf16`.
The learner binds its precision mode before capture for prepared projections
and packed router projections. See the [verification limits](../docs/reports/gate-relaxations-2026-12-27.md).

* `--fused-layer-norm` uses [row kernels](common/fused_norms.py) on contiguous
  NVIDIA FP32 inputs of width 128, 192, 256, 384 or 512 with Triton installed.
  Each router round folds three residual adds into normalization. Backward
  computes input gradients and partial affine gradients together, then sums
  the partials without atomics. Unsupported inputs, narrow Q/K heads and
  functional summary norms retain their existing paths.
* `--compile-learner` uses [dynamic full graphs](common/learner_fusion.py).
  Borel 2 captures the public stream, each whole round summarizer, private
  rank encoder, planned private decoder, 68-slot grid and candidate scorer
  separately. The scorer includes the action tower, all four router rounds,
  grid reviews, reads and writes, final norm and logits. The critic captures
  its rank stack and value head together. Borel 3 captures batched public
  rounds and the entire private pass through the requested exits. For the
  default 512-column layout the compiled reference scorer can use a wider
  block up to 65,536 padded moves to avoid splitting ordinary lists. The fast
  learner uses the compiled critic instead of fixed-size CUDA replay.
  Host validation and layout planning, sparse auxiliary labels, losses and
  optimizer steps remain outside. No-grad calls, singleton or empty batches
  and legacy unplanned decoders keep their eager path.

CUDA uses Inductor, CPU uses AOT eager. Each entry uses `fullgraph=True` and
`dynamic=True`. Changing the exit schedule, mask backend, packed versus
blockwise layout or number of attention blocks can require a new graph.
Zero and one are special sizes in Dynamo. Measure cold compilation separately
from steady state. Full capture does not imply one GPU kernel.

[Registered attention ops](common/compiled_attention.py) keep the existing
Triton report/feedback, grid init/review and tiled masked/ragged launches
opaque, including their backwards. Each exposes fake metadata and saved
softmax statistics. Native LayerNorm is visible to Inductor unless the
separate fused switch selects the registered Triton norm. Within a compiled
graph, gates, hidden projections, short attention products and Q/K norms use
native tensor operations in place of the eager-only, size-dependent L40S
specializations. The precision and checkpoint restrictions above still apply.

### L40S dispatch audit

The local profile for update 12508, process update 2, was saved under
`.work/scheme-c-recovery-20261226/download/results/profile/` in the original
checkout (ignored). Use the final row of `metrics.jsonl`, `manifest.json`
and `rank-0-update-2-learn.json`. The following reconstruction matches both
native LayerNorm counters. There are no per-call stacks in the aggregate.

| Calls per actor microbatch | Source |
| ---: | --- |
| 53 | Router, four rounds of seven state and six head norms, then coda |
| 16 | Grid, six axis/FFN norms, final slots, four reads, three writes, two reviews |
| 18 | Private rank encoder, four layers of four plus two output norms |
| 1 | Candidate rank readout |
| 12 | Three private decoder layers of four |
| 4 | Attention input, readout, trunk and state |
| 9 | Public encoder, four pairs and final norm |
| 17 | Two summary layers of eight and final norm |

30 microbatches × 130 = 3,900 actor calls in each direction. The 16-slot
critic has 18 per call. The counters imply 30 joint and 29 extra gradient
batches (15 extra optimizer steps split into chunks of at most 256), plus six
forward-only value refreshes (5,461 samples in chunks of 1,024). This gives
5,070 forwards, 4,962 input gradients and 4,962 affine gradient kernels.

The two launch APIs in the top table total 135,211. The full JSON adds 750
`cuLaunchKernelEx` calls. Its 145,160 CUDA records include 9,154 memory
operations and 45 optimizer annotations, leaving 135,961 kernels. Views,
strides and transposes are often host metadata operations. Their counts cannot
be added to the launch count or assigned to individual lines from this file.
Borel 3 was absent from this trace.
