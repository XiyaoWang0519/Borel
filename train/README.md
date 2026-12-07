# train/: module map

The production path is `train.history_ddp` → `HistoryDDPTrainer(HistoryTrainer)` in
`train.history_ppo` → `HistoryCollector` in `train.history_rollout` → `gd.VecEnv`.
"history" is simply the name of the current model family (a Transformer that reads the
public event history of a match), not a sub-feature.

Modules are called by path from cluster job scripts and local evaluation kits, so do
not rename or move them. See also [eval/](../eval/README.md),
[tests/](../tests/README.md) and [docs/TRAINING.md](../docs/TRAINING.md).

## Files

Status: **prod** = on the training path with the current run's flags (as of
2026-11-29); **opt-in** = selected by a flag the current run does not set; **diag** =
diagnostic or experiment tool; **legacy** = the earlier MLP (multi-layer perceptron)
players, kept so old checkpoints load and CI runs.

### Entry points and configuration

| File | Status | What it is |
|---|---|---|
| `__init__.py` | - | Package marker |
| `history_ddp.py` | prod | `python -m train.history_ddp`: one trainer per rank, gradients averaged over ranks |
| `history_shared_reduce.py` | opt-in | `--ddp-backend ipc`: gradient sum on the GPUs while several ranks share a card (CUDA IPC within a card, NCCL between cards) |
| `history_ppo.py` | prod | `HistoryTrainer`: PPO update, checkpoint, resume; also a one-process CLI |
| `history_config.py` | prod | `HistoryPPOConfig`, validation, CLI flags, `RESUME_OVERRIDES` |
| `checkpoint_average.py` | diag | Mean of N checkpoints of one lineage, for evaluation only (cannot be resumed) |

### Model and inputs

| File | Status | What it is |
|---|---|---|
| `history_model.py` | prod | **Reference forward pass**: `HistoryPolicyConfig`, `DecisionInputs`, actor, critic, checkpoint read/write |
| `history_decoder.py` | prod | Multi-layer private cross-attention decoder; observation masking (`--private-obs-mode`); the extra step bucket for round summaries |
| `history_round_summary.py` | opt-in | **Route A** (`--round-summary-tokens`): the `RoundSummarizer`, the host planner and reference forward that cut a match into rounds, and the pieces the caches share (`RoundStreamView`, `extend_round_items`). See [Route A](#route-a-round-summaries) |
| `history_attention.py` | prod | Causal and private attention calls (SDPA, PyTorch's attention kernel) |
| `history_activation.py` | prod | ReLU or leaky ReLU, shared by actor, critic and fast paths |
| `history_candidates.py` | prod | Extra candidate-scorer inputs (afterstate, context) and the critic's seat inputs |
| `history_rank_encoder.py` | opt-in | 15-rank structured private frontend (`--private-rank-layers`): the lossless 16-drawer split of the observation, `RankFieldPrivateEncoder`, the candidate rank readout (`--candidate-rank-readout`) and the stacked forward for merged snapshots |
| `history_candidate_router.py` | opt-in | Multi-round ISAB candidate/board interaction head (`--candidate-router-rounds`) and optional shared-round Loop mode (`--candidate-share-rounds`) |
| `history_candidate_router_kernel.py` | opt-in | Pure-FP32 Triton report/feedback forward and backward kernels (`--candidate-router-triton`, CUDA only) |
| `history_aux.py` | prod | Auxiliary prediction heads and their labels and losses |
| `history_response.py` | prod | Labels for the opponent-response and next-trick-leader heads, from public events |
| `public_history.py` | prod | Public event tokens, `TOKEN_SCHEMA_VERSION`, per-match streams |

### Rollout, population and losses

| File | Status | What it is |
|---|---|---|
| `history_rollout.py` | prod | `MatchEventStore`, `SequenceRolloutBuffer` (learner batches), `HistoryCollector` |
| `history_population.py` | prod | Past snapshots of this lineage used as partners and opponents; archive and its behaviour probe |
| `advantages.py` | prod | NumPy advantage estimation |
| `history_gradients.py` | prod | Gradient clipping that reuses the norms for logged metrics |
| `history_habit.py` | diag | Planted-habit experiment (`--habit-pack`): fixed styled opponents |

### Inference caches and speed paths

Each of these must compute the same function as `history_model.py` (some differ only in
floating-point summation order). Background: [docs/topics/speed.md](../docs/topics/speed.md).

| File | Status | What it is |
|---|---|---|
| `history_inference.py` | prod | **"cache" 2**, batched KV (attention key/value) cache: one set of tensors per policy and match. Base class of 3 and 4; also used by `eval.batched` and search |
| `history_paged_cache.py` | prod | **"cache" 3**, the same computation stored in pages of one shared pool (`--rollout-paged-cache`). With `--rollout-decoder-kv-cache` (learner) or `--rollout-snapshot-decoder-kv-cache` (snapshot seats, opt-in) the pages also hold each private-decoder layer's projected key/value, written once per token instead of re-projected at every decision |
| `history_triton_cache.py` | opt-in | **"cache" 4**, non-paged cache whose copies are Triton GPU kernels (`--rollout-triton-cache`); cannot be combined with the paged cache; refuses round summaries |
| `history_cache.py` | test only | **"cache" 1**, single-environment reference cache for the old offline history tower in `belief_model.py`; only tests import it |
| `history_paged_attention.py` | prod | Backend choice for attention read straight from the pages (`--rollout-triton-paged-attention`) |
| `history_paged_attention_kernel.py` | prod | The Triton kernel behind it (CUDA only) |
| `history_snapshot_batch.py` | prod | One merged actor call over the stacked weights of all snapshot opponents (`--batch-snapshot-policies`). With `--batch-snapshot-encoder` too, the stacked copy (`SnapshotHeads`, grown 4 slots at a time) is the only one on the GPU: the trainer keeps population snapshots on the CPU (`HistoryPopulation(snapshot_device="cpu")`) |
| `history_cuda_graphs.py` | opt-in | CUDA graph capture of the decision path (`--rollout-private-graphs`); refuses the current architecture and round summaries |
| `history_decision_graphs.py` | opt-in | Bucketed CUDA graphs of the learner's decision forward, private decoder included (`--rollout-decision-graphs`); measured slower under MPS (docs/reports/speed-hf-rtx6000-2026-12-04.md); refuses round summaries |
| `history_transfers.py` | prod | Packs mixed-dtype arrays into one host/GPU copy |

### Legacy MLP

The Transformer training path still imports some of these, so "legacy" does not mean
removable: `history_model.py` imports `mlp` and `select_actions` from `model.py` and the
checkpoint reader/writer from `ckpt.py`; `history_ppo.py` imports the RNG helpers from
`ckpt.py`. It imports none of `policy.py`, `dmc.py`, `logs.py`, `buffer.py`, `styles.py`
or the belief modules.

| File | What it is | Used by |
|---|---|---|
| `model.py` | MLP scoring towers (DMC and Stage B players) | `eval.policies`, `eval.batched`, history actor |
| `ckpt.py` | Atomic checkpoint save/load and RNG state | **all** trainers and loaders |
| `logs.py` | Round logs for offline probes | `dmc.py`, tests |
| `buffer.py` | Replay buffer of completed rounds | `dmc.py`, `logs.py` |
| `policy.py` | Stage B policy: softmax over a set pruned by the frozen M1 MLP | `eval.policies`, `eval.batched` |
| `dmc.py` | Stage A trainer (Deep Monte Carlo) | `scripts/preflight.sh` in CI, `eval.stage_b_baseline` |
| `styles.py` | Style vectors of heuristic bots | `eval.policies` (`styled:`), `eval.crossplay`, `eval.stage_b_baseline` |
| `belief_model.py` | Offline hidden-hand ("belief") towers | `history_cache.py`, tests |
| `belief_probe.py` | Offline belief comparison CLI | `eval.arena --belief-logs`, `belief_model.py` |

## Where the training recipe lives

There is **no config file** for the Transformer. A run is defined by command-line flags:
`python -m train.history_ddp --help`. Most are declared in `build_parser`
(`history_config.py`); `history_ddp.build_parser` adds `--world-size`, `--spread-gpus`,
`--ddp-backend` and `--ddp-global-minibatch`. The flags of the live run are recorded in
[docs/TRAINING.md](../docs/TRAINING.md). [configs/*.json](configs/README.md) are for the
legacy DMC trainer only.

## Three contracts of a config option

An option can matter in three separate places. Check each one.

| Contract | Where | Consequence |
|---|---|---|
| Fresh run | `HistoryPPOConfig` field and `build_parser` flag (`history_config.py`); validation in `__post_init__` | Defines a new lineage |
| Stored architecture | `HistoryPolicyConfig` (`history_model.py`), filled by `HistoryPPOConfig.policy_config`, saved as `model_config` through `config_record` (`history_model.py`) | Loading calls `HistoryPolicyConfig(**model_config)`: removing or renaming a saved field breaks old checkpoints; changing a default changes the meaning of checkpoints that omit it |
| Resume | `RESUME_OVERRIDES` (`history_config.py`), used via `--resume-set KEY=VALUE` | The saved `config` replaces the command-line one; only `--updates` and these keys can change it. Absent saved keys take today's defaults, unknown ones are ignored (`HistoryPPOConfig.from_payload`) |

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
  Only when used: `habit`, `habit_init`, `init_checkpoint`.
- An averaged checkpoint carries `averaged_from`.
- Contents are tensors, NumPy arrays and primitive values. No project class is pickled:
  classes are rebuilt by today's constructors, so parameter names, constructor defaults
  and the forward math are the compatibility surface.

## Checklist: adding a model input or changing the actor

Rules first:

- **Default off**, so existing checkpoints load unchanged: omit the field from
  `config_record` at its default and create new modules only when it is on (module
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
2. **Config:** `history_config.py` (field, validation including incompatible
   combinations, `policy_config`, flag; `RESUME_OVERRIDES` only if switching mid-run is
   intended).
3. **Reference model:** `history_model.py` (`HistoryPolicyConfig`, `config_record`,
   actor/critic modules, `decision_states`, `candidate_features`, `candidate_outputs`),
   plus `history_decoder.py` if the decoder reads it.
4. **A new per-decision tensor** goes into `DecisionInputs` and every place that builds
   or copies one:
   - training: `history_rollout.py` (buffer storage, `training_batch`, `_infer_group`),
     `history_population.py` (`freeze_decision_inputs`, `decision_inputs_on_device`,
     `serialize_`/`deserialize_decision_inputs`: the behaviour probe is saved in
     checkpoints), `history_cuda_graphs.py`;
   - evaluation: `eval/history_policy.py` (`decision_inputs`, `batch_inputs`),
     `eval/batched.py`, `eval/danlm/batched_arena.py`, `eval/back_return_trial.py`,
     `eval/private_attention_audit.py`.
5. **Parallel forward implementations:**

   | Implementation | What to do |
   |---|---|
   | `history_snapshot_batch.py` | Reimplements the decision path over stacked weights. Update `merged_log_probs`, the stacked parameter lists and `validate_actor` |
   | `history_cuda_graphs.py` | Pass the input through the captured graph, or reject in `PrivateDecisionGraphs.__init__` / config validation |
   | `history_inference.py`, `history_paged_cache.py` (`_append`, `_merged_append`), `SlabHistoryCache` in `eval/danlm/batched_arena.py` | Only if the public stream **encoder** changes: each has its own incremental append. `history_triton_cache.py` reuses the base append |
   | `history_paged_attention.py`, `history_paged_attention_kernel.py` | Only if the encoder's **attention** itself changes: they recompute it straight from the cache pages (FP32, head depths in `DEPTHS`). `require_triton` refuses what they do not support |
   | Route A, `round_summary_tokens > 0` (all of the above) | Implemented in the reference forward, `BatchedHistoryCache`, `PagedHistoryCache` (page span, decoder K/V pages), the merged snapshot encoder and its decoder K/V, the collector and the learner; the DanLM `SlabHistoryCache` serves round 0 only. Rejected by the Triton cache, both CUDA-graph classes, the forked search cache, the NumPy Botzone actor, `habit_pack`, learner cache prefill and per-round habit streams |
   | Rank field frontend, `private_rank_layers > 0` | The reference model and the merged snapshot head (`rk.*` / `rr.*` stacked tensors, each layer's two attention bias tables pre-assembled per round level when a slot is written; `rank_field_stacked`). The caches only encode the public stream, so they are unchanged. Rejected by both CUDA-graph classes, the NumPy Botzone actor and its export, and the private attention audit |
   | `eval/botzone/numpy_actor.py` | Pure NumPy copy for Botzone. Reject in `validate_architecture` (called at export and at load) what it does not implement; if it does implement it, check `POLICY_PREFIXES` in `eval/botzone/export.py`. It implements the current decoder architecture (Dec 4, 2026); `tests/test_botzone.py` checks it against torch |

6. **Callers of the scorer.** Check these when `candidate_logits` / `candidate_outputs`
   gain an argument (verify with `grep -rn "candidate_" train eval play`):

   | Call | Callers |
   |---|---|
   | `candidate_outputs` | `history_ppo.py` (`minibatch_loss`) |
   | `candidate_logits` | `history_cuda_graphs.py`, `eval/batched.py`, `eval/danlm/batched_arena.py`, `eval/search.py`, `eval/back_return_trial.py`, `eval/private_attention_audit.py` (the audit refuses decoder actors) |
   | `candidate_log_probs` (wraps the above) | `history_model.py` (`act`, `explore`), `history_ppo.py`, `history_rollout.py`, `history_population.py`, `history_habit.py`, `eval/history_entropy.py`, `play/server.py` |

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

## Route A: round summaries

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
  public prefix (`mask_public_obs` reads it); the effective prefix travels in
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

Boundaries: not in `RESUME_OVERRIDES` (a fresh-lineage choice), omitted from `config_record` at 0
(old checkpoints load unchanged, same-seed weights and outputs bit for bit), and rejected by the
Triton cache, CUDA graphs, decision graphs, the forked search cache, the NumPy Botzone actor,
`habit_pack` and learner cache prefill. The DanLM arena serves a route A actor in round 0 only
(a DanLM game is one round). `bench/round_summary_probe.py` asks whether a trained actor reads its
summaries (swap/zero flips, attention mass); acceptance is `tests/test_history_round_summary.py`.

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
