# train/: module map

The production path is `train.history_ddp` → `HistoryDDPTrainer(HistoryTrainer)` in
`train.history_ppo` → `HistoryCollector` in `train.history_rollout` → `gd.VecEnv`.
"history" is simply the name of the current model family (a Transformer that reads the
public event history of a match), not a sub-feature.

Modules are called by path from cluster job scripts and local evaluation kits, so do
not rename or move them. See also [eval/](../eval/README.md),
[tests/](../tests/README.md) and [docs/TRAINING.md](../docs/TRAINING.md).

## Files

**prod** marks the path used by Lemma and Theorem in the December 13 checkpoints.
**opt-in** marks an optional implementation. **diag** marks a diagnostic or experiment.

### Entry points and configuration

| File | Status | What it is |
|---|---|---|
| `__init__.py` | - | Package marker |
| `history_ddp.py` | prod | `python -m train.history_ddp`: one trainer per rank, gradients averaged over ranks. All ranks agree on rank 0's lineage before creating the population or writing the first event. At startup and after each update a single Gloo MAX over signed pairs checks the minimum and maximum FP64 sum of each parameter tensor. Nonfinite or unequal sums fail on all ranks |
| `history_shared_reduce.py` | prod | `--ddp-backend ipc` packs gradients into per-rank CUDA buffers. Leaders sum locally in rank order and use NCCL between cards. Each peer owns one IPC handle per shared allocation. Release borrowed tensors before the owners exit |
| `history_ppo.py` | prod | `HistoryTrainer`: PPO update, checkpoint, resume; also a one-process CLI |
| `history_config.py` | prod | `HistoryPPOConfig` (one declaration per option, from which the CLI flags, `RESUME_OVERRIDES` and `policy_config` are generated), validation |
| `checkpoint_average.py` | diag | Mean of N checkpoints of one lineage, for evaluation only (cannot be resumed) |

### Model and inputs

| File | Status | What it is |
|---|---|---|
| `history_model.py` | prod | **Reference forward pass**: `HistoryPolicyConfig`, `DecisionInputs`, actor, critic, checkpoint read/write |
| `history_decoder.py` | prod | Multi-layer private cross-attention decoder; observation masking (`--private-obs-mode`); the extra step bucket for round summaries |
| `history_round_summary.py` | prod | **Round summaries** (`--round-summary-tokens`): the `RoundSummarizer`, the host planner and reference forward that cut a match into rounds, and the pieces the caches share (`RoundStreamView`, `extend_round_items`). See [round summaries](#round-summaries) |
| `history_attention.py` | prod | Causal and private attention calls (SDPA, PyTorch's attention kernel) |
| `history_activation.py` | prod | ReLU or leaky ReLU, shared by actor, critic and fast paths |
| `history_candidates.py` | prod | Extra candidate-scorer inputs (afterstate, context) and the critic's seat inputs |
| `history_rank_encoder.py` | prod | 15-rank structured private frontend (`--private-rank-layers`): the lossless 16-drawer split of the observation, `RankFieldPrivateEncoder`, the candidate rank readout (`--candidate-rank-readout`) and the stacked forward for merged snapshots |
| `history_critic.py` | opt-in | 16-slot four-hand rank-field critic (`--critic-rank-layers`, Borel 2 component 6a): organizes the observation and three hidden hands into 15 rank drawers plus one global drawer (training-only) |
| `history_candidate_router.py` | prod | Multi-round ISAB candidate/board interaction head (`--candidate-router-rounds`), one independent module per round |
| `history_candidate_router_kernel.py` | prod | Pure-FP32 Triton report/feedback forward and backward kernels (`--candidate-router-triton`, CUDA only) |
| `history_aux.py` | prod | Auxiliary prediction heads and their labels and losses |
| `history_response.py` | prod | Labels for the opponent-response and next-trick-leader heads, from public events |
| `public_history.py` | prod | Public event tokens, `TOKEN_SCHEMA_VERSION`, per-match streams |

### Rollout, population and losses

| File | Status | What it is |
|---|---|---|
| `history_rollout.py` | prod | `MatchEventStore`, `SequenceRolloutBuffer` (learner batches), `HistoryCollector` |
| `history_population.py` | prod | Past snapshots of this lineage used as partners and opponents; archive and its behaviour probe |
| `advantages.py` | prod | NumPy advantage estimation |
| `q_boost.py` | opt-in | Q-boosting advantages and critic targets (Fan and Farina 2026), used by `eval/q_offline.py` and online `--vrpo` (`SequenceRolloutBuffer.finalize_vrpo`) |
| `q_critic.py` | diag | Candidate-scoring Q critic warm-started from the V critic (flat MLP or structured rank critic) and `expected_value`, used by `eval/q_offline.py` and online `--vrpo` |
| `history_gradients.py` | prod | Gradient clipping that reuses the norms for logged metrics |

### Inference caches and speed paths

Each of these must compute the same function as `history_model.py` (some differ only in
floating-point summation order). Background: [docs/topics/speed.md](../docs/topics/speed.md).

| File | Status | What it is |
|---|---|---|
| `history_inference.py` | prod | **"cache" 2**, batched KV (attention key/value) cache: one set of tensors per policy and match. Base class of 3; also used by `eval.batched` and search |
| `history_paged_cache.py` | prod | **"cache" 3**, the same computation stored in pages of one shared pool (`--rollout-paged-cache`). With `--rollout-decoder-kv-cache` (learner) or `--rollout-snapshot-decoder-kv-cache` (snapshot seats) the pages also hold each private-decoder layer's projected key/value, written once per token instead of re-projected at every decision |
| `history_paged_attention.py` | prod | Backend choice for attention read straight from the pages (`--rollout-triton-paged-attention`) |
| `history_paged_attention_kernel.py` | prod | The Triton kernel behind it (CUDA only) |
| `history_learner_graphs.py` | opt-in | CUDA graph replay for the learner's rank encoder, causal public stream and round summarizer. Larger inputs run the original modules. Each backward completes before the next replay |
| `history_grouped_router.py` | prod | `--rollout-grouped-router` runs the candidate router and belief grid on real rows with separate projection weights per policy. The rank encoder and merged Triton paged cache reuse these kernels when padding is heavy. Requires CUDA and Triton. Grouped projections use IEEE FP32 by default |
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

The [evaluation guide](../eval/README.md#historical-evaluations) explains how to reproduce pre-Borel runs.

## Where the training recipe lives

There is **no config file** for the Transformer. A run is defined by command-line flags:
`python -m train.history_ddp --help`. Each run option is a `HistoryPPOConfig` field
(`history_config.py`) whose flag `build_parser` generates; `history_ddp.build_parser` adds
`--world-size`, `--spread-gpus`, `--ddp-backend` and the `--ddp-global-minibatch` field. The flags of the live run are recorded in
[docs/TRAINING.md](../docs/TRAINING.md).

## Three contracts of a config option

An option is declared once, as a `HistoryPPOConfig` field made with `_opt`
(`history_config.py`): default, help text, choices, and two switches. The field `foo_bar`
becomes the flag `--foo-bar` (a `bool` is an off-by-default switch); `resume=True` puts it
in `RESUME_OVERRIDES`; `policy=True` copies it into `policy_config()` (a field name instead
of True copies it only while that switch is nonzero, as the router and rank-field sizes
are). The option then matters in three places:

| Contract | Where | Consequence |
|---|---|---|
| Fresh run | The `_opt` declaration; validation in `HistoryPPOConfig.__post_init__`, architecture rules in `check_architecture` (shared with `HistoryPolicyConfig`) | Defines a new lineage |
| Stored architecture | A `HistoryPolicyConfig` field (`history_model.py`) of the same name, filled by `policy_config` and saved as `model_config` through `config_record`; declare it with `_arch(default)` so the record omits it while it is off (`_arch(default, "switch")`: while that switch is off) | Loading calls `HistoryPolicyConfig.from_record(model_config)`: removing or renaming a saved field breaks old checkpoints unless it is listed in `RETIRED_POLICY_KEYS`; changing a default changes the meaning of checkpoints that omit it |
| Resume | `resume=True`, used via `--resume-set KEY=VALUE`, typed by the field's annotation | The saved `config` replaces the command-line one; only `--updates` and these keys can change it. Absent saved keys take today's defaults, unknown ones are ignored (`HistoryPPOConfig.from_payload`) |

`tests/test_history_config.py` pins the generated flags, resume keys and the live recipe's
`config_record`.

`quiet=True` (Borel 2 options, December 2026) keeps an option out of the stored `config`
of checkpoints and manifests while it holds its default (`config_dict`), so a run with
every Borel 2 switch off writes the same records as before they existed. Loading fills
absent keys with today's default as for any option.

Removing an option: list its stored key and the value it always had in `RETIRED_OPTIONS`
(`history_config.py`) or `RETIRED_POLICY_KEYS` (`history_model.py`). A stored config with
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

- `checkpoint_payload` (`history_model.py`): `stage`, `lineage`, `init`, `teacher`,
  `token_schema`, `seed`, `model_config`, `model`, `critic`, `optimizer`, `config`,
  `progress`, `rng`. `ckpt.save_checkpoint` adds `schema_version`.
- `HistoryTrainer.payload` (`history_ppo.py`) fills those and adds `population`,
  `run_identity`, `resume_count`, `source_changes`, `config_changes`; the RNG record
  gains `sampler` and `sampler_device`, and `float32_precision` records the requested
  and effective FP32 matmul precision (`--tf32`, `history_transfers.float32_precision_record`).
- `--fused-adam` is a CUDA-only optimizer setting. The default uses ordinary Adam.
  `_restore_adam` takes the implementation from the requested config before loading the
  saved parameter groups, so the step counters follow the implementation when switching.
  This applies to both optimizers and to an extended actor.
- An averaged checkpoint carries `averaged_from`.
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
3. **Reference model:** `history_model.py` (`HistoryPolicyConfig`, `config_record`,
   actor/critic modules, `decision_states`, `candidate_features`, `candidate_outputs`),
   plus `history_decoder.py` if the decoder reads it.
4. **A new per-decision tensor** goes into `DecisionInputs` and every place that builds
   or copies one:
   - training: `history_rollout.py` (buffer storage, `training_batch`, `_infer_group`),
     `history_population.py` (`freeze_decision_inputs`, `decision_inputs_on_device`,
     `serialize_`/`deserialize_decision_inputs`: the behaviour probe is saved in
     checkpoints);
   - evaluation: `eval/history_policy.py` (`decision_inputs`, `batch_inputs`),
     `eval/batched.py`, `eval/danlm/batched_arena.py`.
5. **Parallel forward implementations:**

   | Implementation | What to do |
   |---|---|
   | `history_snapshot_batch.py` | Reimplements the decision path over stacked weights. Update `merged_log_probs`, the stacked parameter lists and `validate_actor` |
   | `history_grouped_router.py` | Keep the grouped projection layout and the choice of row or candidate identity in sync with the router. Check slot reuse, gaps, unequal candidate counts, logits, rank features and new event projections against the padded path |
   | `history_learner_graphs.py` | If the rank encoder, public stream or round summarizer changes, check the live parameter list, static input shapes, padding and gradient accumulation across replay and eager chunks |
   | `history_inference.py`, `history_paged_cache.py` (`_append`, `_merged_append`), `SlabHistoryCache` in `eval/danlm/batched_arena.py` | Only if the public stream **encoder** changes: each has its own incremental append |
   | `history_paged_attention.py`, `history_paged_attention_kernel.py` | Only if the encoder's **attention** itself changes: they recompute it straight from the cache pages (FP32, head depths in `DEPTHS`). `require_triton` refuses what they do not support |
   | Round summaries, `round_summary_tokens > 0` (all of the above) | Implemented in the reference forward, `BatchedHistoryCache`, `PagedHistoryCache` (page span, decoder K/V pages), learner prefill, the merged snapshot encoder and its decoder K/V, the collector and the learner. The DanLM `SlabHistoryCache` serves round 0 only. The NumPy player requires a decoder actor. The forked search cache rejects round summaries |
   | Rank field frontend, `private_rank_layers > 0` | The reference model and the merged snapshot head (`rk.*` / `rr.*` stacked tensors, each layer's two attention bias tables pre-assembled per round level when a slot is written; `rank_field_stacked`). The caches only encode the public stream, so they are unchanged. Rejected by the NumPy Botzone actor and its export |
   | `eval/botzone/numpy_actor.py` | Pure NumPy copy for Botzone. Reject in `validate_architecture` (called at export and at load) what it does not implement; if it does implement it, check `POLICY_PREFIXES` in `eval/botzone/export.py`. It implements the current decoder architecture (Dec 4, 2026); `tests/test_botzone.py` checks it against torch |

6. **Callers of the scorer.** Check these when `candidate_logits` / `candidate_outputs`
   gain an argument (verify with `grep -rn "candidate_" train eval play`):

   | Call | Callers |
   |---|---|
   | `candidate_outputs` | `history_ppo.py` (`minibatch_loss`) |
   | `candidate_logits` | `eval/batched.py`, `eval/danlm/batched_arena.py`, `eval/search.py` |
   | `candidate_log_probs` (wraps the above) | `history_model.py` (`act`), `history_ppo.py`, `history_population.py`, `play/server.py` |

   An actor with `candidate_rank_readout` needs the rank tokens of the same call: pass
   `rank_out=actor.rank_out()` to `decision_states` and `rank_tokens=actor.rank_tokens(rank_out)`
   to `candidate_logits` / `candidate_outputs`, which raise without them (fail closed).
   Wrappers that replace `decision_states` (`eval/steering.py`) forward keyword arguments.

   For critic inputs, also check `history_ppo.py` (`critic_seats` and both critic calls)
   and `history_rollout.py` (`seat_features`).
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

Use a fresh lineage. The following single-process starting configuration uses the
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
2. **Candidates.** After collection and before learning, `eval.rerun.SeatRerunner(prepare=False)`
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
