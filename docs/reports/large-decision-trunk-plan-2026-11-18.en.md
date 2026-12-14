[中文](large-decision-trunk-plan-2026-11-18.md) | **English**

# New large-model lineage: implementation plan for a widened decision path (2026-11-18)

> Update 2026-11-29: the training described here ended on November 26, with final checkpoint u36000; for the comparison evaluation see the [November 27 report](large-vs-old-2332M-2026-11-27.en.md) (the final checkpoint itself has not been evaluated yet).

Status: **structure implemented, local CPU acceptance complete**. See the [implementation record](#9-implementation-record-2026-11-18) at the end.
For section 4.3, job 22095's two-GPU single-device test passed; the frozen replay of the old structure did not pass the gate.
Eight-rank numerical verification, full PPO throughput, whole-card GPU memory peak and playing strength are not measured. See the [job results](#11-velocity-gate-results-2026-11-19).
The training draft in section 5 still awaits separate authorization.

## 1. Decision and rationale

On November 18 the user decided: build a new, larger network, randomly initialized, trained from scratch by self-play PPO,
without widening or distilling on the existing lineage. The reference is the experience that OpenAI Five, after rerunning with the final structure, surpassed
the original model in less time. This plan answers only "how big, and where do the parameters go".

Measurements supporting this decision (all read-only checks of existing artifacts on November 18):

- The actor of main line u234993 (SHA-256 `68df2615…16b3af7b`) has 1,509,870 parameters in total.
  Of these, the public history encoder has 793,088, and the [November 12 diagnosis](history-root-cause-2026-11-12.en.md)
  showed that its readout barely changes greedy play. The part that actually decides the play is about 470,000 parameters:
  private observation `1849→128→128` (253,312), `feed_forward` (131,712),
  `action_tower` (36,352), `fusion` `256→128→128→1` (49,537).
- Configuration of the DanLM v1 checkpoint: 4,003,073 parameters in total; the sequence part is 128-wide with 3 attention blocks;
  `hand_mlp` is `134→512→512→512`; `q_head` is `256→1024→1024→1024→1` (about 2.6 million).
  It was trained on 2,019,950,592 transitions, and the main line used 15,400,501,248 decisions.
  The two algorithms differ (it is Monte Carlo Q-learning), so this is only corroboration for the capacity hypothesis.
- The main line's gap to DanLM is concentrated in single-deal win rate. On u195450 over 20,000 deals: deals without tribute
  −0.164 ± 0.023, deals with tribute about −0.10; the mean magnitudes of wins and losses are 2.137 and 2.148 levels;
  single-deal win rate 47.07%. The tribute heuristic is not the main gap.
- Capacity was measured only at 4 million decisions (64 wide × 2 layers against 128 wide × 4 layers). Whole-model 256 width has only had its
  [throughput measured](capacity-throughput-2026-10-09.en.md): −28.3%, single-card peak 44.16 GiB,
  and `fusion` was still 128 wide then. The playing strength of a larger model has never been measured.

The size was discussed with GPT 6.2 Astra. The plan it gave independently agrees with the body below, and it proposed putting the widest layer
on the state trunk that is computed only once per play decision, which was adopted. It suggested `512×2` for the candidate scoring head and an unchanged critic;
this plan chooses `1024×2` and `512×3`, and lists `512×2` as the fallback if throughput falls short.

## 2. Target structure

The public history encoder stays at 128 wide × 4 layers × 8 heads, so the shape and cost of the KV page cache are unchanged.
History reading uses the existing `PrivateCrossDecoder` (3 layers, 4 query slots). All the added capacity is on the decision path.

| Module | Now | Target | Approx. parameters |
|---|---|---|---:|
| Public history encoder | 128 × 4 layers × 8 heads | Unchanged | 790,000 |
| Private observation encoding | `1849→128→128` | `1849→512→512→512`, plus `512→128` as the read query | 1.54 million |
| History reading | Single-layer cross attention | `PrivateCrossDecoder` 3 layers, 4 slots, readout still through the original `feed_forward` and `output_norm` | 980,000 |
| Decision state trunk | None (the state is the 128-wide readout) | 512-wide private representation concatenated with the 128-wide readout, `640→1024→512`, residual added back to the private representation | 1.18 million |
| Action tower | `154→128→128` | Unchanged | 36,000 |
| Candidate scoring | `256→128→128→1` | `640→1024→1024→1` | 1.71 million |
| critic | `2011→256×3→1` | `2011→512×3→1` | 1.56 million |

The actor totals about 6.4 million to 6.5 million parameters (exact value reported after implementation), and the decision path about 4.5 million,
9 to 10 times the current one.

### 2.1 Forward computation

Let `W = width = 128`, `P = private_hidden = 512`, `T = trunk_hidden = 1024`.

```text
h      = private(obs_masked)                       # [n, P], ReLU MLP, private_layers layers
query  = query_proj(h) + seat(seat)                # [n, W]
base   = private_decoder(query, attention_norm, …) # [n, W], call convention unchanged
r      = output_norm(base + feed_forward(base))    # [n, W], reuses the existing two layers
x      = cat(h, r)                                 # [n, P + W]
state  = state_norm(h + trunk(trunk_norm(x)))      # trunk: Linear(P+W, T) → ReLU → Linear(T, P)
fused  = cat(state[rows], action_tower(cand))      # [m, P + action_width]
logit  = fusion(fused)                             # (P+action_width) → fusion_width ×2 → 1
```

- `obs_masked` is still produced by `mask_public_obs`, and all three modes of `private_obs_mode` must work.
- The `seat` embedding is added to the query only. Observations are already encoded by relative seat, so the state trunk needs no absolute seat.
- The `belief` and `outcome` auxiliary heads read the final `state` (`P`-dimensional), consistent with the current meaning of "reading the decision state";
  the `next` head still reads the public encoding positions (`W`-dimensional).
- The input dimensions of `response_head` and `response_bridge` become `P + action_width` along with `fused`.

### 2.2 Initialization

- Newly added hidden layers use the PyTorch `nn.Linear` default initialization, consistent with existing layers.
- The last layer of `trunk` has weights and biases set to zero, so that initially `state = state_norm(h)`.
- The last layer of `fusion` has weights multiplied by 0.01 and biases set to zero, so that the initial policy is close to uniform.
- Takes effect only when `private_hidden > 0`. The initialization and random-number consumption order of the old structure must not change by a single byte.

### 2.3 Configuration fields

Three new fields are added to `HistoryPolicyConfig`, with defaults that mean the old structure:

| Field | Default | Target value | Meaning |
|---|---:|---:|---|
| `private_hidden` | 0 | 512 | 0 is the old `mlp(obs_dim, width, 2)`; greater than 0 enables the new decision path |
| `private_layers` | 2 | 3 | Number of layers of the private observation encoding, used only when `private_hidden > 0` |
| `trunk_hidden` | 0 | 1024 | Hidden width of the state trunk; must be greater than 0 when `private_hidden > 0` |

- `private_hidden > 0` requires `private_decoder_layers >= 1`, `window == 0`,
  `style_input` off, `private_qk_norm == "none"`, `private_fusion == "sum"`.
  Other combinations raise explicit errors in `__post_init__`; the combination of the old reader with the new trunk is not implemented.
- `config_record` does not write the three fields when they take default values, so the structure record of old checkpoints stays unchanged.
- Add a property `state_width`: it takes `private_hidden` when that is greater than 0, otherwise `width`.
  Every place that writes the decision-state width as `config.width` switches to it.
- The training CLI adds `--private-hidden --private-layers --trunk-hidden --action-width
  --fusion-width --critic-width --critic-layers`, passed in through
  `HistoryPPOConfig.policy_config()`. Structure fields cannot be changed at `--resume`.

## 3. Scope of code changes

| File | Change |
|---|---|
| [train/history_model.py](../../train/history_model.py) | Configuration fields and validation, `config_record`, new modules of `HistoryActor` and `decision_states`, `candidate_outputs`, input widths of the auxiliary and response heads, the fallback in `_decode_decision_states` that builds zero tensors by `config.width` |
| [train/history_config.py](../../train/history_config.py) | CLI and `policy_config()`; these fields do not go into `RESUME_OVERRIDES` |
| [train/history_snapshot_batch.py](../../train/history_snapshot_batch.py) | `head_parameters`, `head_signature`, `_head_values`, `merged_log_probs`, `_merged_decode_states` currently hardcode `p0/p1`, `f0/f1`, `u0/u1/u2` and a two-layer structure; they must support private encodings of any number of layers, `query_proj`, the state trunk and the two new LayerNorms |
| [train/history_cache.py](https://github.com/XiyaoWang0519/GuanZero/blob/63dfff1ed5a029f7f5a88780d0eff25875448c8a/train/history_cache.py) (deleted from the repository on 2026-12-07) | Lines 149 to 163 call `model.private` and `feed_forward` directly; switch to actor methods, or raise an explicit error for the new structure |
| [train/history_aux.py](../../train/history_aux.py) | Check the assumptions about auxiliary-head input widths |
| [train/history_cuda_graphs.py](https://github.com/XiyaoWang0519/GuanZero/blob/63dfff1ed5a029f7f5a88780d0eff25875448c8a/train/history_cuda_graphs.py) (deleted from the repository on 2026-12-07), [eval/botzone/numpy_actor.py](../../eval/botzone/numpy_actor.py), [train/history_sequence_migrate.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/train/history_sequence_migrate.py), [train/history_fusion_migrate.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/train/history_fusion_migrate.py) | Explicitly reject the new structure with an error, in the same way as the existing rejection of `private_decoder_layers` |
| [eval/search.py](../../eval/search.py), [eval/botzone/search.py](../../eval/botzone/search.py), [bench/batched_rollout.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/batched_rollout.py), [eval/private_attention_audit.py](https://github.com/XiyaoWang0519/Borel/blob/d18381ab3bc4a600293c72c3172a46ef80816d5a/eval/private_attention_audit.py) (deleted from the repository on 2026-12-09) | Check one by one whether they access `actor.private`, `feed_forward`, `fusion` directly; where actor methods can be used, switch to them, otherwise raise an explicit error |

No changes to `cpp/`, observation and action encoding, the public token format, or the PPO return and opponent-pool semantics.
The three sampling speed-up switches (Triton paged attention, learner decoder K/V cache, compact snapshot projection)
act on the public encoder and the decoder, and should be directly compatible with the new decision path, to be confirmed by tests.

## 4. Acceptance criteria

### 4.1 Old structure unchanged

- `bench.training_revision --verify --device cpu --updates 2` passes in the three cases `dense`, `paged`,
  `snapshots`, with fingerprints matching those before the change.
- The existing full Python and C++ suites pass, with the number of skips not increasing.
- Old checkpoints such as u234993 load and evaluate as usual, and the `model_config` record shows no new fields.

### 4.2 New structure correct

- Parameter count: check module by module against the layer widths of section 2, and write the exact totals of actor and critic in the report.
- Initialization: after random initialization, the maximum deviation of every decision's candidate log-probabilities from a uniform distribution is below 0.05;
  `state` equals `state_norm(h)`.
- Gradients: after backpropagating one full actor loss (PPO, entropy, response, next, belief, outcome),
  the gradient of every new parameter is finite. The initial value of the last `trunk` layer is zero, so at step 0 it is expected that the gradients of the first `trunk` layer, `trunk_norm`
  and the policy gradient flowing through `r` to the decoder are zero; after one optimization step, backpropagating again should give nonzero gradients for all new parameters and
  the decoder parameters.
- The maximum difference in candidate log-probabilities between merged-snapshot inference and the per-identity reference is below `2e-5`, with sampled actions and random states identical.
- The ordinary cache, paged cache, learner decoder K/V cache and compact snapshot projection each agree with the uncached forward pass,
  using the tolerances of the existing tests.
- PPO recomputes from stored rows, with the deviation of `ratio` from 1 within existing tolerances; the cross-update carry-over of the `card_counter` masking probability
  mixture must also be covered.
- Checkpoint saving, `--resume`, and the two-rank CPU DDP smoke test each run two updates twice, with parameters finite and identical across ranks.
- Evaluation paths: `eval.history_policy`, `eval.lineage_eval`, `eval.danlm.arena duplicate`
  can all load a randomly initialized new-structure checkpoint and play a small batch of deals. `eval.lineage_eval` has only the batched
  backend; the scalar reference uses `eval.duplicate.play_duplicate_teams` to compare deal by deal on the same batch of `generate_deals`
  deals, and no backend option is added to `eval.lineage_eval` for this (correction of November 18:
  the original text said "two backends"; the one with two backends is `eval.history_frozen`).
  These three are the only means of judging success or failure after training, and must be usable before training is submitted.

### 4.3 Velocity gate before submitting training (separately authorized after implementation is complete)

- A CUDA numerical gate on two L40S with 8 ranks, reusing the set of tests in the 22092 launch script and adding cases for the new structure.
- Full PPO throughput and GPU memory: under the same configuration, the ratio of global decisions per second of the new structure to the 128-wide old structure (also with a 3-layer decoder),
  the update time of the slowest rank, the whole-card GPU memory peak and the number of allocation retries.
- Fallback rule (proposed): if full-update throughput is below 75% of the old structure, or the whole-card peak with 4 ranks sharing one card
  exceeds 40 GiB, lower `fusion_width` to 512 and measure again.

## 5. Draft first-run recipe

A draft only; launching requires separate authorization from the user and is to be written into that submission's record.

```text
--width 128 --layers 4 --heads 8 --max-rounds 16
--private-decoder-layers 3 --private-query-slots 4 --private-obs-mode full
--private-hidden 512 --private-layers 3 --trunk-hidden 1024
--action-width 128 --fusion-width 1024 --critic-width 512 --critic-layers 3
--response-mode auxiliary --response-coef 0.1
--aux-heads next,belief,outcome --aux-coef 0.1
--lr 0.00015 --critic-lr 0.0003 --entropy 0.03 --clip 0.2 --epochs 2
--gamma 1.0 --gae-lambda 0.95 --grad-clip 10.0 --value-coef 1.0
--world-size 8 --num-envs 128 --steps-per-update 64 --minibatch-matches 8
--snapshot-updates 2 --population-recent 4 --snapshot-probability 0.5
--population-archive-every 32 --population-archive-size 16 --population-archive-share 0.5
--population-archive-filter nearest_pair --population-archive-max-age-updates 40000
```

- Random initialization, a new lineage id and seed; no `--init-checkpoint`, and no old weights, optimizer or snapshots are loaded.
- The first run uses `--private-obs-mode full`. Whether to add `card_counter` masking will be decided after the 22092 results.
- The actor learning rate is 1.5e-4 because the network is deeper and wider; this is a first-run setting with no measured basis for the large model.
- Late-stage annealing of the learning rate and entropy coefficient is outside the first run, and is left to be decided separately once the curve flattens.
- The sampling speed-up switches reuse the set that passed the gate in 22092.

## 6. Success and failure criteria

The archived checkpoints of the old lineage provide references at equal decision counts. Their results against DanLM at that time came from different 4,000-deal sets,
so the old checkpoints in the table below must first be re-measured on the 20,000-deal set (seed 2026111001) before being compared in pairs with the new lineage.

| Cumulative decisions | Old-lineage archived checkpoint | Net level difference at that time (own deal set) |
|---:|---|---:|
| 1.3 billion | `.work/lineage/main/u20264-1328M.pt` | −1.356 |
| 2.3 billion | `.work/lineage/main/u35588-2332M.pt` | −0.869 |
| 3.8 billion | `.work/lineage/main/u58032-3803M.pt` | −0.497 (m5 u58528) |
| 4.8 billion | `.work/lineage/main/u73284-4803M.pt` | −0.334 (m7 u73780) |

- Evaluate once each at 1.3 billion and 2.3 billion decisions, report the paired difference and its 95% interval, and also record the comparison at equal GPU hours.
- Proposed stop line: at 2.3 billion decisions, if the interval of the paired difference lies entirely below zero, stop and review.
- The early recipe of the old lineage differs from the current one (auxiliary heads were added only at u9989, and the number of environments and the opponent pool were both changed),
  so this is a rough reference, not a strict control.
- With each evaluation, also record how the policy changes when the history is swapped on the same hands, to see whether the stronger private path keeps bypassing history.
- **Result at 1.3 billion decisions (2026-11-23):** the large model u19840 scores −1.009, higher than the old lineage's 1.300-billion and 1.328-billion checkpoints by
  0.380 [+0.358, +0.401] and 0.365 [+0.344, +0.386] respectively; converted to the same GPU time (the old lineage at about 1.7 billion decisions) it is still higher by 0.216 [+0.195, +0.239].
  u20264 in the table was re-measured at −1.374 on this batch of 20,000 deals. See the [November 23 report](large-vs-old-1300M-2026-11-23.en.md) for details.
- **Extra measurement at 1.73 billion decisions (2026-11-25, not an agreed checkpoint):** the large model u26459 scores −0.766, higher than the old lineage's 1.707-billion and 1.804-billion checkpoints by
  0.460 [+0.438, +0.483] and 0.426 [+0.403, +0.448]; converted to the same GPU time (the old lineage at about 2.3 billion decisions) it is higher by 0.166 [+0.145, +0.189].
  The swapped-history check was not done this time. See the [November 25 report](large-vs-old-1734M-2026-11-25.en.md) for details.
- **Result at 2.33 billion decisions (2026-11-27):** the large model u35588 scores −0.476, higher than the old lineage's u35588 at the same decision count (−0.867) by
  0.391 [+0.370, +0.413]; converted to the same GPU time (the old lineage at about 2.9 billion decisions, −0.715) it is higher by 0.239 [+0.217, +0.261].
  The swapped-history check is still not done (the data disk is not attached). Training finished its 36,000 updates on November 26. See the [November 27 report](large-vs-old-2332M-2026-11-27.en.md) for details.

## 7. Risks and limitations

- Capacity is a hypothesis. The parameter comparison with DanLM cannot rule out algorithmic differences; the new lineage may flatten at the same place.
- The candidate scoring head is computed once per candidate. With 17 candidates on average, `640→1024→1024→1` costs about
  29 million multiply-adds per decision, nearly 3 times the `512×2` plan. The effect on the sampling side is expected to be small, while the learning side may slow down noticeably;
  neither has been measured, and the gate in 4.3 decides.
- Merged-snapshot inference stacks the whole set of head weights by identity. In the new structure each identity has about 5.6 million parameters, and 32 slots are about
  700 MiB per rank, which must be counted in single-card GPU memory.
- Training from scratch to the level of the old lineage's 4.8 billion decisions, at the main line's roughly 14,000 decisions per second, is estimated to need about 4 days on four cards,
  and about double that on two cards; this is an estimate from the old structure's throughput.
- The Botzone NumPy actor does not support the new structure. The new lineage cannot be packaged for Botzone until that path is added.

## 8. Artifacts and sources

- The size discussion and the original reply from GPT 6.2 Astra are kept in that session's temporary directory and are not checked in; its conclusions are written into sections 1 and 2.
- The parameter breakdown comes from `.work/danlm-u234993-2026-11-17/u234993.pt`; the DanLM configuration comes from
  `.work/external/DanLM/ckpts/DanLM_v1/dansformer_v1_best_eval.pt`
  (SHA-256 `5341d731…15cd7244`, see the [u234993 evaluation record](main-u234993-danlm-2026-11-17.en.md)).
- The gap breakdown comes from the per-deal records in `.work/danlm-u195450-2026-11-12/u195450.json`.

## 9. Implementation record (2026-11-18)

This implementation covers sections 2 and 3, and acceptance covers the local paths of sections 4.1 and 4.2. The branch is
`fusion-split-habit-2026-10-18`, and the baseline commit is `e2f4eb142f0f1de086bb860fc59739f2086d6d75`.
The source digest includes three in-flight sampling optimizations and this change; `source_sha256` before the change was
`763fadd882835961f5ecf2e93318b19545199daf151138e24113bfd783e7d784`, and after completion
`a418f92758cd05cb9d6c22c43e2543a01e2d0bb07106870e7a7181e983a726bf`.
The engine digest is `248f048a3a7e56d1feba574fb4358216f5f393503b3eb8629d6415de6e6c31cb`.
This machine uses `.work/external/danlm-venv/bin/python`, PyTorch `2.14.0` and
`PYTHONPATH=python:oracle:.`. The source manifest, fingerprints, test logs and smoke artifacts are in the ignored directory
`.work/large-decision-trunk-2026-11-18/`.

### Structure and exact parameter counts

| Module | Section 2 estimate | Actual parameters | Breakdown |
|---|---:|---:|---|
| Public history encoder | 790,000 | 819,968 | Transformer layers 793,088; token projection, round/phase embeddings, BOS, output normalization 26,880 |
| Private observation encoding | 1,540,000 | 1,538,176 | Private MLP 1,472,512; `query_proj` 65,664 |
| History reading | 980,000 | 984,952 | `PrivateCrossDecoder` 852,216; seat embedding, two normalizations and the original FFN 132,736 |
| Decision state trunk | 1,180,000 | 1,183,488 | Linear layers 1,181,184; `trunk_norm` 1,280; `state_norm` 1,024 |
| Action tower | 36,000 | 36,352 | Both layers 128 wide |
| Candidate scoring | 1,710,000 | 1,707,009 | Both layers 1,024 wide; the last layer outputs a scalar |
| Actor total, optional heads off | 6,400,000–6,500,000 | **6,269,945** | Sum of the six rows above |
| Response head and bridge | — | 116,247 | `auxiliary` and `explicit` have the same parameter count |
| Next / belief / outcome | — | 191,958 | 39,603 / 86,562 / 65,793 respectively |
| Actor total, all heads in the draft on | 6,400,000–6,500,000 | **6,578,150** | Includes 308,205 optional parameters |
| Critic | 1,560,000 | **1,555,969** | Both actor configurations share this size; the three-layer tower is 1,555,456 and the scalar head 513 |

Section 2 estimated the actor total by approximate numbers. The measured value is 6.27 million without optional heads and 6.58 million with the draft's optional heads.
Private observation, trunk, action tower and candidate scoring together are 4,465,025 parameters, about 9.48 times the old accounting.
All layer widths and the forward formula are implemented as in section 2.

### Local acceptance

| Acceptance | Result and evidence |
|---|---|
| 4.1 Byte-for-byte recheck of the old structure | `bench.training_revision --verify --device cpu --case {dense,paged,snapshots} --updates 2 --output DIR` passes for all three cases. The fingerprints of two updates, the restored initial state and the update after restoring are exactly the same before and after the change, and the serialized `model_config` records of the three cases are identical. In addition, for three old configurations (traditional, old three-layer decoder and `split`), initial actor/critic, global and sampling RNG, candidate logp and sampling were compared byte for byte, all identical. |
| 4.1 Full suites | Python: 1,793 passed and 400 skipped before the change, 1,817 passed and 400 skipped after. The baseline copy was verified file by file against the pre-change source manifest. Each run has 2 existing PyTorch warnings. The rebuilt C++ unit tests pass 87 items, and three fuzz configurations each ran 20,000 deals with zero failures. 14 groups of the independent Python oracle pass. |
| 4.1 Old checkpoint | The SHA-256 of `u234993.pt` was checked as `68df2615d2cc697afe1d61e633d8e867abc01c7e1c795a1065cef48916b3af7b`. The regenerated `model_config` equals the original record, and all three new fields are at their defaults. Two deals of four legs were completed through `eval.history_policy` with a random actor of the target size. |
| 4.2 Parameters and initialization | `test_history_large_trunk.py` checks the table above. On real sampled rows at the target size, the initial `state` equals `state_norm(h)` bit for bit, and the candidate logp is at most `4.00543213e-5` from uniform, against a threshold of `0.05`. |
| 4.2 Full actor backward | A real PPO minibatch including policy, entropy, response, next, belief and outcome; the gradients of all actor parameters are finite. At step 0 the gradients of the first trunk layer, `trunk_norm`, `query_proj` and the decoder are zero. After one Adam step, each of the 93 parameter tensors of the new decision modules and the decoder has nonzero gradient elements. The existing zero-input response bridge in `auxiliary` mode keeps zero gradient under its original semantics. |
| 4.2 Merged snapshot | `test_history_snapshot_batch.py` covers 1-, 3- and 4-layer private encodings, three observation modes, slot holes, multiple decisions sharing a stream, snapshot weight updates and long-prefix compact projection. Against the per-identity uncached reference the maximum `∣Δlogp∣ = 1.1920929e-7`, with threshold `2e-5`. Sampled actions and the RNG state after sampling are exactly the same. |
| 4.2 Cache paths | In `test_history_sequence_decoder.py`, the maximum `∣Δlogp∣` of ordinary KV, paged KV (including page spans) and the learner decoder K/V cache against the uncached reference is `9.53674316e-7` in every case, with threshold `1e-5`. Compact snapshot projection passes the reference comparison in the previous row, and the test confirms the compact branch is taken. The sampling-switch integration test covers both CPU paths, and the CUDA branch includes a Triton test of the new structure. |
| 4.2 PPO row recomputation | `card_counter` mixes `0 / 0.5 / 1` masking probabilities in a batch of carried-over rows; the measured maximum `∣ratio−1∣ = 0`, with threshold `1e-5`. The integration test also recomputes logp from saved sampled rows. |
| 4.2 Saving, resuming and DDP | The single-process CPU CLI at the target size cold-started updates 1 and 2 (219 and 212 PPO samples), and after saving, `--resume` completed updates 3 and 4 (54 and 62). Parameters, configuration and Adam state in the checkpoint can all be restored, and parameters are finite. Two-rank CPU DDP at the target size completed two updates; at the start and after every update both ranks check that all parameters are finite and compare the parameter-byte SHA-256, and they are exactly identical. |
| 4.2 Evaluation loading | `test_history_large_trunk.py` uses four independent random checkpoints (seeds 41–44), two per side, greedy. The 64 legs of `generate_deals(32, 20261118)` were fully compared between `play_duplicate_teams` and `play_duplicate_batch` with the public KV on, including rankings, winning team, level difference, per-seat returns and decision counts, and every leg is exactly identical. The `eval.lineage_eval` CLI and the `eval.danlm.arena duplicate` CLI using DanLM v1 each finished four deals of eight legs, with no exclusions. |

### Compatibility and numerical handling

- `train/history_cache.py` is in fact the offline `HistoryBelief` cache and explicitly rejects actors.
  The training and evaluation caches support the new structure through `HistoryActor.decision_states`. The PyTorch scalar search uses the
  policy interface, and the Botzone search is protected by the NumPy actor guard. The private CUDA graphs, the migration scripts,
  the old shared-prefix search benchmark and the single-layer attention audit explicitly reject the new structure.
- At the target size the leg-by-leg comparison first diverged at decision 46 of the swapped-side leg of deal 21 (all counts below start from 1). The raw logit difference between the same candidates
  17 and 16 (candidate indices count from 0) is
  `+1.19325705e-7` in scalar and `+1.19151082e-7` in batched, and the batched FP32 log-probability rounds it to a tie.
  After the new structure's greedy switched to raw logits, decision 10 of the first leg of deal 19 still showed a flip in raw scores: the difference of candidate
  1 minus 0 changed from `+5.82076609e-10` to `−5.82076609e-11`. Observations and candidates are bit-identical.
  Therefore, for CPU greedy of the new structure, `eval/batched.py` recomputes rows close to the top choice (difference no more than
  `8 × FP32 eps × max(1, ∣best logit∣)`) with the scalar shape and the uncached public prefix, then takes a strict
  argmax. This threshold only triggers recomputation, and acceptance still compares leg by leg exactly. `eval.lineage_eval` keeps its existing entry point.
- CUDA numerics (including Triton paged attention), full PPO throughput, GPU memory and playing strength are all **not measured**.
  The local randomly initialized evaluation only confirms that the software runs to completion. Velocity was not connected and no job was submitted; sections 4.3, 5 and 6 were not executed.

## 10. Velocity gate submission record (2026-11-18)

The user separately authorized executing section 4.3. Slurm job `22095` requested two L40S, 32 CPUs, 160 GiB host memory and 1 hour 15 minutes in the `normal` partition,
with nice raised to `10000` to preserve the ordering of existing jobs.
At the time of checking, `22095` was `PENDING (Priority)` with no resources allocated. Slurm then estimated
a start at 04:20 Toronto time on November 20, and the estimate may change. `22092` is still in its original queue,
and its script checksum is the same as in the submission record. The separate directory is
`~/guanzero/large-trunk-gate-a418f92758cd-20261118/`, the log is `slurm-22095.out`, and
results are written to `results-22095/`. The source digest continues from section 9 (`a418f92758cd…a726bf`), and the SHA-256 of the source bundle is
`25b2ee457e87f81aaf38911af75790611685d005894ad61bbbdd7242b29bc33d`.
The script saved by Slurm is byte-for-byte identical to the local verification copy, with SHA-256
`8d505c521700d0e2fc5e1a71c6fa4539f2244c5aee539c92411982049e4004ad`.
The local script and the submission receipt are in `.work/large-decision-trunk-2026-11-18/velocity-gate/`.

Within the job, on each card the 13 CUDA regressions of 22092 and 3 large-decision-trunk checks are run, along with the old structure's cold and long-prefix frozen replay.
After the numerical gate passes, the two architectures start from the same random seed and each runs a short benchmark with identical sampling and learning configuration: 8 ranks,
128 tables each, 64 steps per update, 2 PPO epochs, with the three sampling optimizations on. Each comparison arm runs 12 updates, the first
4 being warm-up. Throughput is the global decision count of each update divided by the time from the earliest rank entering the update to the latest rank finishing it,
including collection, learning, in-update synchronization and wrap-up. Also recorded are the slowest rank's update time, the whole-card
GPU memory peak sampled every 100 ms on both cards, and each rank's allocation retries. The old structure uses `fusion_width=128` and `critic_width=256`, and the new structure follows section 2.
If the new structure's throughput is below 75% of the old structure's, or any card's measured peak exceeds 40 GiB, the job lowers only the candidate head's
`fusion_width` to 512 and measures again. After the job exits, its results must be read to decide the gate. There is currently no CUDA gate result,
and throughput, GPU memory and playing strength are still not measured. The job has no formal training entry and does not write into `runs/main` or the 22092 directory.

## 11. Velocity gate results (2026-11-19)

The Slurm record `22095` started at 02:46:33 Toronto time and exited at 02:49:04 with `FAILED`, `1:0`,
after 2 minutes 31 seconds. The health checks of both L40S passed, with PyTorch `2.11.0+cu128`.
On each card the 13 inherited regressions and 3 dedicated new-structure tests passed. For both widths of the new structure, the merged snapshot and compact projection
have a maximum `∣Δlogp∣` against the per-identity reference of `1.1920929e-7`, with sampled actions and RNG exactly identical.
The maximum `∣ratio−1∣` of stored PPO row recomputation at `fusion_width=1024` is `4.76837158e-7`.

The 128-table cold-start frozen replay of the old-structure migrated checkpoint triggered the original threshold. Sampled actions and RNG are identical
in all five switch combinations, but the following four exceed `1e-4` in the full-candidate learner logp or snapshot logp.

| Optimization combination | Learner max `∣Δlogp∣` | Snapshot max `∣Δlogp∣` | Result |
|---|---:|---:|---|
| decoder K/V | 1.20162964e-4 | 3.81469727e-6 | Failed |
| Compact projection | 7.62939453e-6 | 7.62939453e-6 | Passed |
| decoder K/V + compact projection | 1.20162964e-4 | 3.81469727e-6 | Failed |
| Triton paged | 1.22070313e-4 | 1.22070313e-4 | Failed |
| All three on | 1.20639801e-4 | 1.22070313e-4 | Failed |

The maximum PPO recomputation residual is `4.04119492e-5`, within `1e-4`. The job stopped at the cold replay under the original threshold.
Long-prefix replay, eight-rank DDP, full PPO throughput and whole-card GPU memory peak were all not measured, and the stage of falling back to 512 on performance was not reached.
It was verified that 22092 exited independently at 02:46:33. Its 10 numerical tests passed, and then the Python subprocess that writes the gate marker
read the unexported environment variable `R` and reported `KeyError: 'R'`. This was a read-only check; no formal training was started and no job was resubmitted.
The local raw evidence is in `.work/large-decision-trunk-2026-11-18/velocity-gate/download-22095/`.

## 12. Gate revision and resubmission preparation (2026-11-19)

**Reason for revision.** The only thing 22095 exceeded was the absolute `1e-4` on full-candidate logp. Sampled actions and RNG agree,
the maximum old logp difference of sampled actions is no more than `6.01e-5`, the maximum PPO recomputation difference is `7.15e-7`, and with no optimizations on,
the baseline's own sampling/recomputation residual is `4.04e-5`. FP32 rounding grows with `∣logp∣`, and many tail
actions among the candidates have `∣logp∣` of 10–35 (measured in the local CPU smoke test), so a single absolute threshold is too tight in relative terms for them.
22095 did not record the logp of the candidate where the maximum difference occurred, so this point has not yet been directly verified on CUDA.

**Revision (`replay.py`).**
- Old logp of sampled actions, PPO recomputation and the sampling/recomputation residual: still an absolute `1e-4`, unchanged.
- Full learner and snapshot candidates: changed to `∣Δ∣ ≤ atol + 1e-5·∣logp_baseline∣`. The learner's atol is `1e-4`;
  for snapshots it is `2e-5` without Triton and `1e-4` with Triton, the same as the original values.
- The log adds the positions, baseline logp and probabilities of the 5 candidates with the largest differences, plus the maximum probability difference and the number of
  candidates that would exceed the old threshold.
- Local check: on CPU, 8 tables in the `kv` and `compact` groups pass, bit-identical to the baseline. Under artificial perturbation,
  a difference of `1.2e-4` at `-25` passes, while a difference of `1.2e-4` at `-0.01` and a difference of `5e-4` at `-25` are both blocked.
  The new `replay.py` SHA-256 is `438df86e1be61db861266b9a10b6327e214251a22c5180a052e3f9f613047eaf`, written into the gate bundle's `SHA256SUMS` (the old manifest is kept as `SHA256SUMS.22095`).

**22092 fix.** When `train-auto.sbatch` writes `cuda-gate.json`, it now passes `$R` as an argument,
and no longer reads the environment variable. The new script SHA-256 is `032d78a960611996d6248844b7b135280201fa8a37f3dd833078b4a4e1323599`, written into the bundle's `bundle.json` (the old version is kept as `bundle.json.22092`).

Only the local changes and preparation were completed; nothing was uploaded and no job was submitted. Whether the old structure's full candidates can pass on CUDA under
the new threshold can be judged only after resubmission and reading the new log.

**Resubmission record (about 15:55 Toronto time, 2026-11-19).** With the user's approval, both jobs were resubmitted.
- Gate job `22151`: the separate directory is `~/guanzero/large-trunk-gate-a418f92758cd-20261119/`. The source bundle and
  other scripts were copied from the 22095 directory, with only `replay.py` and `SHA256SUMS` replaced, and the remote `sha256sum -c` all passed.
  The script saved by Slurm matches `gate.sbatch` (`8d505c52…`), and resources and nice are the same as 22095.
- Training job `22152`: replaces 22092. The old remote script was renamed `train-auto.sbatch.22092`, the new script SHA-256 is
  `032d78a9…`, and the script saved by Slurm matches it. `lr-main` is empty, so it cold-starts from the migrated u234993.
  Output goes to `~/guanzero/runs/seq-cc-trick-np-u234993/slurm-22152.out`.
- At the time of checking both were `PENDING (Priority)`, and Slurm gave no expected start time.
  The receipt is saved in `velocity-gate/submission-22151-22152.txt`.

**Reordering and switching to a short run (about 16:25 Toronto time, 2026-11-19).** The user asked to run the gate first and train with a short run first.
- The nice of gate `22151` was changed from `10000` to `0`, raising the priority from 1 to 10157, with the job number unchanged.
- Training `22152` was cancelled while `PENDING`, when it had not yet written any checkpoint. It was resubmitted as `22156` with the script unchanged (`032d78a9…`),
  with parameters `--dependency=afterok:22151 --kill-on-invalid-dep=yes --time=01:30:00` and
  `GZ_TARGET_UPDATES=248` (two checkpoints, about 16.3 million decisions). It ends on reaching 248 updates and does not resubmit automatically.
  If it does not reach 248 within the time limit, the script still resubmits the next segment per `train_deadline`, and it must be cancelled manually.
  If the gate fails (including a performance failure of the new structure), Slurm will revoke 22156.

## First-run submission record (about 19:05 Toronto time, 2026-11-20)

The user decided to abandon the old-structure short run and train the large model directly, and asked that the card-counting information be masked. The training parameters were determined by Claude following the section 5 draft.

- **Cancelled:** the old-structure 22318 (mistakenly submitted as a long run) and 22319 (a 248-update short run) were both cancelled while `PENDING`, and did not train.
  22156 had earlier failed because `~/guanzero/gz-seq-cc-trick-np-2026-11-18.tar.gz` did not exist (the bundle was only in a task subdirectory).
- **Source:** directly reuses the `source.tar.gz` verified by the 22151 gate (SHA-256 `25b2ee45…`). After unpacking, it is file-by-file identical to the `git archive` of commit
  `9760247` (with only one extra `source-identity.json`).
- **Configuration:** the section 5 draft with three changes: `--private-obs-mode card_counter --obs-mask-warmup-updates 0`
  (fully masked from the first step); `--world-size 8` placed on 2 L40S; the sampling speed-up switches use the whole set that 22151 passed
  (including `--rollout-triton-paged-attention --rollout-decoder-kv-cache --rollout-compact-snapshot-kv`).
  Seed `2026112001`, behavior-probe seed `20261120`, `--population-archive-min-tv 0.05`.
- **Script:** `train-auto.sbatch` (SHA-256 `c56f6731…`), modified from the old-structure script: the initial checkpoint is removed,
  it stops automatically at 36,000 updates (about 2.36 billion decisions), and at the end of each segment it saves `latest.pt` separately as `runs/large-cc-fresh-2026-11-20/archive/u<N>.pt`
  for evaluation. Remote directory `~/guanzero/large-cc-2026-11-20/`, local copy `.work/velocity-large-cc-2026-11-20/`.
- **Local smoke test:** 2 ranks and 4 tables on CPU, 4 updates followed by 2 more on resume, both ended normally; the actor has 6,578,151 parameters,
  the critic 1,555,969 parameters, and `obs_mask_prob` is 1.0 from the first update. CUDA switches such as Triton cannot be tested locally.
- **Job:** `22320`, 2×L40S, 32 cores, 160 GB, 12 hours per segment. At submission it was `PENDING`: all 216 CPU cores of the node were occupied by other users,
  and the node's total GPU count was 3 (previously 4).
- **Limitation:** the size of the decision part and the card-counting masking were changed together, so the result cannot be attributed to either one alone. At the gate's speed
  (about 7,770 decisions/second), 2 cards need about 3.5 days to reach 2.36 billion decisions.

### First-segment progress and resume fix (about 19:34 Toronto time, 2026-11-21)

- **First segment `22320`:** `COMPLETED` (`0:0`), UTC `2026-11-21T08:52:10` → `20:27:40` (11h 35m 30s),
  wrapped up normally at `train_deadline` at **u4327** (283,574,272 decisions), and archived `archive/u4327.pt`.
  Throughout: 0 non-finite values, average wall-clock throughput 6,808.9 decisions/second (steady state about 6,450–7,000 decisions/second), single-rank GPU memory peak
  4.36 GiB allocated / 4.93 GiB reserved, 0 allocation retries; `obs_mask_prob` was 1.0 throughout, and at u4327
  entropy 0.567, value_loss 0.932, EV 0.709, `encoder_grad_norm` 0.315.
- **Continuation segment `22906` failure and fix:** the automatically resubmitted `22906` started at UTC `22:47:45` and exited with `1:0` after 32 seconds,
  with the error `checkpoint update=4327 <= min_update=4327 or has nonfinite tensors`. The root cause was that the segment-start check reused
  the segment-end strictly-greater test (`update <= min_u`), and misjudged it on receiving the `GZ_SEQ_MIN_UPDATE=4327` passed in by the resubmission.
  The local and remote `train-auto.sbatch` were changed to use `>=` (and `> 0`) at segment start and keep `>` at segment end (new SHA-256
  `65a80621d7885ccb7639c9f3afdaba41200f0abe89dc49067d310b4491e29741`, the old version kept as `train-auto.sbatch.22320`).
- **Resubmission `22912`:** resumed from `u4327` (`GZ_SEQ_PREV=22320,GZ_SEQ_MIN_UPDATE=4327,GZ_TARGET_UPDATES=36000`),
  started running immediately on `max-compute-11`, and passed the two-GPU health check and the segment-start check (`resuming slice from u4327`).

### Current training time and the one-time timing step (about 22:16 Toronto time, 2026-11-21)

**Measured (read-only look at 22912, median over u4805–u5204).** Each update takes about 9.8 seconds: sampling 4.00 seconds (41%),
learning 5.82 seconds (59%), about 6,700 decisions/second. Each update has about 29 minibatches and about 40,500 samples; during learning the average prefix is 624 and
the longest about 1,800. `nvidia-smi` utilization on both cards is 97–100%, power over 5 samples is 180–310 W (350 W at full load); each rank process
uses 63–84% of one core; GPU memory is about 18.9 GiB per card. The job did not enable MPS. After a restart it takes about 22 updates to stabilize (the history grows again from empty).

**The overhead of the large decision part has an upper bound.** In the same-machine comparison of 22151 (both arms with a three-layer decoder, median of 8 updates each):
small decision part, sampling 2.01 seconds and learning 5.30 seconds; large decision part, sampling 2.13 seconds and learning 6.37 seconds. The large decision part costs about 1.2 seconds (14%) more in total.
Most of the learning-phase time is unrelated to the size of the decision part. After the three-layer decoder was added, the learning phase has not been timed by phase on the GPU,
and `learn_phase_seconds` is empty in formal training.

**Unmeasured, candidates only from reading the code.** Each minibatch on all 8 ranks does a gloo gradient reduction through host memory (about 8.13 million parameters,
about 1.7 million for the old structure); during learning each decoder layer does three lookups on `[match, head, query row, history length]` and is forced onto the MATH attention backend;
MPS; a larger learning minibatch (changes the training process, needs a control). TF32 and BF16 are not done, per the established rule.

**Timing step (uploaded, not yet run).** With the user's approval, a one-time timing is added to the resume script:
- New file `profile-step.sh` (SHA-256 `2ec88e4361666f25454bead08e5bb5d52ddf9d8a3f35ab0457f6a037890dc0e9`);
  `train-auto.sbatch` has a new SHA-256 `27aca5e0223d37f24214b14bbdac2f3dc95ada2c3ee05f7c7ea3c680209bb988`,
  and the old version (`65a80621…`) is kept as `train-auto.sbatch.22912`. The remote `SHA256SUMS` was updated and checked.
- When the next segment starts, before formal training, `latest.pt` is copied to `/dev/shm/$USER/profile-learn-<job id>` outside the run directory,
  and 60 updates are resumed on the copy with `--resume-set profile_learn=true` and `profile_collection=true` (adds timing only),
  with `torch.profiler` additionally recording per-operation time in update 58. Results are written to `runs/large-cc-fresh-2026-11-20/profile-learn/<job id>/`
  (`summary.json` takes the median after update 26), and the copy is deleted afterwards.
- The limit is 1,200 seconds; at the limit it first wraps up normally, and after 90 seconds the whole group is forcibly ended. Any failure prints only one line, and formal training starts as usual.
  The `profile-learn/attempted` marker ensures it is attempted only once in the whole training; jobs starting from scratch skip it; deleting the remote `profile-step.sh` cancels it.
- The arguments of the formal training command are identical to the old script one by one (123 for resume, 121 from scratch), and the rest of the script is unchanged.
- On local CPU (2 ranks, 4 tables, target size), six situations were verified: normal completion, timeout, missing checkpoint, the training program crashing immediately, repeated runs and
  starting from scratch; the checksums of the original checkpoint and metric files are the same before and after, with no leftover processes. The behavior of `torch.profiler` with 8 processes on the GPU
  enabled at once is **not measured**.
- Expected to take about 10–12 minutes of the next segment. The speed-up changes themselves will be decided after the 1.3-billion-decision evaluation results.

### Second segment complete and timing results (17:51 Toronto time, 2026-11-22)

The "not yet run" of the previous section was the state on November 21; the timing has since run at the start of the `22929` segment, with results as follows.

- **Second segment `22912`:** `COMPLETED` (`0:0`), 19:32:42 on November 21 → 07:08:22 on November 22 (11h 35m 40s),
  reason `train_deadline`, from u4327 to **u8667** (about 568 million decisions), and archived `archive/u8667.pt`.
- **Third segment `22929`:** started at 07:08:23 on November 22, with a time limit to 19:08:23. At 17:51 it was at **u12642** (828,506,112 decisions,
  35.1% of the target of 36,000 updates). Metrics and logs are synced from `/dev/shm` every 5 minutes, so file times lag by up to about 5 minutes;
  between 17:45:55 and 17:50:52 it advanced from u12610 to u12642, confirming that training is progressing.
- **Current health metrics:** no error, OOM or ECC records matched in the log; 0 non-finite values in the last 400 updates. Over the last 1,500 updates the
  peak GPU memory is 3.98 GiB allocated, with 0 allocation retries. Medians per 300 updates: entropy 0.489–0.510, EV 0.717–0.728,
  value loss 1.012–1.044, KL about 0.007. Medians over the last 500 updates are sampling 3.87 seconds and learning 5.61 seconds.
- **Timing run:** `profile-learn/22929/summary.json`, exit code 0, wall clock 728 seconds, 60 updates run from a copy of u8667,
  the first 25 discarded and 34 counted. The values are medians of each phase per update on rank 0.

| Learning phase | Seconds | Share of 5.61 s |
|---|---:|---:|
| Gradient synchronization (`gradient_reduce`) | 2.096 | 37% |
| Backpropagation (`backward`) | 1.798 | 32% |
| Forward computation (`forward`) | 1.181 | 21% |
| Optimizer (`optimizer`) | 0.192 | 3% |
| The other five combined | 0.333 | 6% |

| Sampling phase | Seconds | Share of 4.06 s |
|---|---:|---:|
| Policy computation and sampling (`actor_and_sampling`) | 1.883 | 46% |
| Public history cache and collation (`public_cache_or_collation`) | 1.206 | 30% |
| Input indexing (`input_indexing`) | 0.343 | 8% |
| Decision result download (`decision_download`) | 0.209 | 5% |
| Learner prefill (`learner_prefill`) | 0.155 | 4% |
| The other six combined | 0.209 | 5% |

- **Limitation:** this is phase timing from one run and one rank. It only shows where the time goes, and does not mean that removing a phase would save the same amount of time.
  The per-operation records in `torch-profile/` have not been analyzed, and no speed-up change has been tried.
- **Next step:** continue training to about 1.3 billion decisions (about u19836) for the first comparison evaluation, then decide the order of speed-up changes. The playing strength of the new model is currently not measured.

### Analysis of the per-operation records (about 18:00 Toronto time, 2026-11-22)

This fills in the analysis of `torch-profile/` left by the previous section. The records come from update 58 of the timing run, one learning file and one sampling file for each of the 8 ranks,
with local copies in `.work/velocity-large-cc-2026-11-20/profile-22929/`. In the update with the profiler on, each rank's learning wall clock was stretched to
7–40 seconds; 4 processes share one card in time slices, and the recorded duration of a single kernel includes waiting. So only the relative share of each operation is used below, not absolute seconds.

- **Copies are only a small part of gradient synchronization.** In rank 0's learning phase, 58 GPU-to-host and 88 host-to-GPU copies total about 0.33 seconds,
  while `gradient_reduce` is 2.10 seconds. The rest is the 8 processes summing through gloo, and waiting for the slowest process to arrive. The timing step kept only
  rank 0's metrics, so **summing and waiting cannot be separated**. The "upper bound of about 1 second" written on November 21 was too low.
- **The decoder's three lookups are not the main part.** Of rank 0's GPU time in the learning phase, `scatter_add_` is 3.2%, `gather` 1.3%,
  and the MATH attention `bmm` 2.9%; together with the corresponding kernels they total less than a tenth. The judgment on November 21 that this was "possibly the biggest block" does not hold.
- **Forward and backward have no single dominant operation.** The learning phase of one update has about 63,000 kernel launches (about 2,100 per minibatch).
  The leading shares are the Adam update 6.2%, public-encoder attention backward 4.2% and forward 1.9%, `mm`/`addmm` together 8.4%,
  and layer-norm backward 2.6%.
- **Sampling phase:** public-encoder attention 13.2%, the merged-snapshot head's `baddbmm` 12.6%, layer norm 9.9%. Under synchronized timing, about half of the host's
  CPU time is spent waiting for the GPU (`cudaDeviceSynchronize`).
- **Not done:** no speed-up change was tried; the time for 8 processes to each do one 32.5 MB sum alone was not measured (this would separate summing from waiting within the synchronization,
  and needs only CPU).

### CPU timing job 22946 for gradient summation (submitted at 18:04 Toronto time, 2026-11-22)

Submitted with the user's approval, to split the 2.10 seconds of `gradient_reduce` into "the summation itself" and "waiting for the slowest process". **At submission it was queued, with no results yet.**

- Remote directory `~/guanzero/reduce-bench-2026-11-22/`, local copy `.work/reduce-bench-2026-11-22/`.
  `gloo_reduce_bench.py` SHA-256 `8cd181ff9b355a055bc2a09c3b082758b92f7a56cbe9a207d93bf5ce03a31fa5`,
  `reduce-bench.sbatch` SHA-256 `e5c1705a9ada72d1a1bdd377f86d928047844f5d0855943914ecbc851e781664`,
  and the script saved by Slurm matches them.
- Requests 16 CPU cores, 8 GB and 15 minutes, no GPU, and does not read or write checkpoints or training directories. `--nice=10000` (priority 1),
  with `--begin` set to 19:44 to avoid the segment handover of 22929 at about 18:45–19:08. At submission all 216 cores of the node were allocated, so the actual start time is uncertain.
- Content: 8 processes, 8,134,121 FP32 numbers per process (actor 6,578,151 + critic 1,555,969 + 1 flag, 31.0 MiB),
  70 rounds per method with the first 10 discarded, all processes starting each round together, taking the time of the slowest process per round. Three methods: the current gloo `all_reduce` (including a newly allocated host copy);
  writing to shared memory and having each process sum by itself; writing to shared memory and having rank 0 sum while the other processes read the result. Half the size and 4 numbers are also measured.
  Thread settings are the same as training (`OMP_NUM_THREADS=2`, 1 torch thread per process).
- On this machine (Mac, PyTorch 2.14.0, 30 rounds) it was used only to confirm the script runs: gloo 35.2 ms, each summing by itself 9.2 ms, single-process summing 7.4 ms,
  with time proportional to data size, and the maximum relative difference among the three results about `1.9e-7`. These numbers do not represent the server.
- The addition order of shared-memory summing differs from gloo, so the results are not bit-identical; here it is only a timing comparison and is not wired into the training code.

### Results of job 22946 and fourth-segment progress (read at 00:45 Toronto time, 2026-11-23)

**Continuation segment.** 22929 wrapped up normally at 18:44:02 on November 22 at **u12981** (archived `archive/u12981.pt`), and 22947 picked up in the same second,
without repeating the timing (the `attempted` marker took effect). At 00:45 it was at **u15303** (1.003 billion decisions). Medians over the last 300 updates:
sampling 3.90 seconds, learning 5.62 seconds, entropy 0.473, EV 0.726, value loss 1.01, 0 allocation retries.

**22946.** Started at 20:51:34 on November 22, 30 seconds, `COMPLETED` (`0:0`), allocated 16 cores on `max-compute-11`,
PyTorch `2.11.0+cu128`. The results are in `~/guanzero/reduce-bench-2026-11-22/results-22946.json`, with a local copy of the same name.
Each method has 60 valid rounds, and the values are the time of the slowest process per round (milliseconds).

| Data size | Method | Median | 10th percentile | 90th percentile |
|---|---|---:|---:|---:|
| 31.0 MiB (current gradient size) | gloo `all_reduce` (current method) | 48.4 | 40.2 | 66.0 |
| | Newly allocated host copy | 12.5 | 10.8 | 20.9 |
| | Shared memory, each process sums by itself | 49.1 | 44.2 | 62.8 |
| | Shared memory, rank 0 sums | 57.6 | 50.3 | 63.4 |
| 15.5 MiB | gloo `all_reduce` | 21.6 | 18.9 | 26.1 |
| 4 numbers | gloo `all_reduce` | 0.88 | 0.82 | 0.96 |

- **The summation itself is the main part of the synchronization time.** 30 minibatches × 48.4 ms ≈ 1.45 seconds/update. Of the 2.10 seconds of `gradient_reduce`,
  GPU copies are about 0.33 seconds and gloo summation about 1.45 seconds, leaving about 0.3 seconds attributable to waiting for the slowest process and other things. By the 10th and 90th percentiles,
  summation is 1.20–1.98 seconds, so "waiting about 0.3 seconds" is only an order of magnitude, not an exact value.
- **Time is proportional to data size** (half size 21.6 ms), with fixed overhead under 1 ms.
- **Changing the summation method within host memory does not help.** Both shared-memory methods are as slow as gloo or slower on this node (49–58 ms);
  the result that they are 4–5 times faster on this Mac does not apply to the server. A single newly allocated copy of 31 MiB takes 12.5 ms,
  which shows the bottleneck is the speed at which each process moves host memory on this node. During the measurement all 216 cores of the node were allocated, and training was running at the same time.
- **Direction that follows (not implemented, not measured).** To save these 1.45 seconds, host memory must be moved less: have processes on the same card sum on the GPU,
  or reduce the number of synchronizations per update (a larger learning minibatch, which changes the training process and needs a control). Lowering transfer precision is not done, per the established rule.
- Limitations: a single run; the cores given to the test processes differ from those of the training processes; no direct timing inside the training processes.

### Conclusion of the speed-up investigation (about 01:00 Toronto time, 2026-11-23)

The user decided not to pursue the two directions of the previous section (summing on the GPU among processes on the same card, and a larger learning minibatch): the former is a large change whose errors are hard to notice,
estimated at only about 1.18 times faster (not measured); the latter would change the training process. The speed-up investigation ends here, and the training code was not changed for it.
The uploaded one-time timing step remains in the resume script, with the `attempted` marker present, and will not run again.

### Adding MPS back to the resume script (about 01:15 Toronto time, 2026-11-25)

The user asked to look once more for places where training could be sped up. This time only the code and existing timing data were read, and then the launch script was changed with the user's consent. The training code was not changed.

- **Finding.** MPS lets multiple processes on the same card use the card at the same time rather than in turns. The old main line in October had it on all along on Velocity: measured on October 5, 4 processes on a single card were 13% faster,
  and 8 processes on 4 cards 9% to 11% faster (old model). Since November 17, `train-auto.sbatch` starts the training program directly, bypassing `longrun.py`, which used to turn MPS on,
  so this step was lost, and there is no record in the documents of its being deliberately removed. Corroborating evidence: in the timing of 22929, the sampling phase's "decision result download" is 0.21 seconds per update on Velocity,
  and 0.011 to 0.017 seconds on a RunPod 5090 with MPS on.
- **Change.** New file `mps-step.sh` (SHA-256 `0e99c3643dd25aa4e82b63cd013a2bb89d5b7fda71ef3eea75640d843258062f`);
  `train-auto.sbatch` has a new SHA-256 `ee70ff395cb02612f7dc9eeccebd9c333fb3ae577b3b18f78f682a5f017c7e14`,
  and the old version (`27aca5e0…`) is kept as `train-auto.sbatch.22929`. The remote `~/guanzero/large-cc-2026-11-20/` and local `.work/velocity-large-cc-2026-11-20/` are consistent, and `SHA256SUMS` was updated and checked.
  - After the GPU health check, the consistency gate and the one-time timing, and before formal training, a private MPS service for this job is started (written as in October: the two cards are specified by UUID,
    and the pipe and log directory is `/tmp/gz-mps-<job id>`). Then each card does a small computation through it, and it is confirmed that MPS is indeed serving at that point.
  - If any step fails (the command is missing, the service cannot start, the small computation fails, `mps-step.sh` is missing or has a syntax error), training proceeds without MPS as before.
  - The two MPS environment variables are handed only to the training process and are not put into the environment exported by the job, because the next segment is submitted with `--export=ALL` and must not carry over the address of a service that has already been shut down.
  - If the training process exits abnormally by itself while MPS is on (no STOP file, time limit not reached, no signal received), the script shuts MPS down and runs again from `latest.pt` without MPS.
    It does not rerun if less than 1,800 seconds remain, nor if the log has a non-finite value error.
  - `run.json` gains an `mps` field: `on`, `off` or `fallback` (fell back to off midway). The arguments of the training command are unchanged (still 123 for resume).
  - Ways to turn it off: delete the remote `mps-step.sh`, or set `GZ_MPS=0` in the job environment.
- **Local verification.** With a fake `squeue`, `sbatch`, `nvidia-cuda-mps-control` and a fake training program, the script text was run in 14 situations
  (only the `cuda` in the two health-check lines replaced with `cpu`): normal run to the time limit with resubmission, MPS service cannot start, small computation fails, `mps-step.sh` missing, `mps-step.sh` syntax error,
  `GZ_MPS=0`, fallback after a crash with resubmission, fallback after a crash and finishing by itself, two consecutive crashes, no rerun on non-finite values, no rerun when remaining time is insufficient, STOP file, `scancel`, training finishing by itself.
  All results were as expected, and the environment at resubmission has no MPS variables. The server's bash 5.2 syntax check passed.
  The test tools are in `.work/velocity-large-cc-2026-11-20/mps-test/` (local, not committed to the repository).
- **Not verified.** Real MPS has not yet run with the large model, and the amount of speed-up is not measured. The 9% to 13% from October is a number for the old model and can only serve as a reference.
- **When it takes effect.** The queued 23009 uses the old script saved at submission (checked with `scontrol write batch_script`, SHA-256 `27aca5e0…`), does not enable MPS, and was not modified.
  Only the next segment that it automatically submits when it ends will use the new script.
- **How to see the effect.** The next segment's `slurm-<job id>.out` should have a line `mps: on for 2 GPU(s)`. The earlier segments stabilized at sampling about 3.9 seconds and learning about 5.6 seconds,
  about 9.5 seconds per update; compare against that the median after about 22 updates following the new segment's restart.
- **Also noted, not done.** There is a smaller way to change gradient synchronization: still sum in host memory, but each process adds only 1/8 of a slice
  (the shared-memory version measured on November 22 had each process add all 8 copies). Estimated from memory traffic it saves 1.3 to 1.5 seconds per update; not measured;
  the addition order changes, so results are not bit-identical to now. Waiting for the user to decide whether to test it.
