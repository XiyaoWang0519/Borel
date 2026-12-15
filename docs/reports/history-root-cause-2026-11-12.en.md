[中文](history-root-cause-2026-11-12.md) | **English**

# Root-cause diagnosis of history use in u184140 / u195450 — 2026-11-12

Addendum, 2026-11-13: [a large-sample diagnosis of the current filtered pool](filtered-history-diagnosis-2026-11-13.en.md)
found one CPU cache / re-encoding numerical difference among 5,119 labeled decisions (maximum probability TV 0.1704%,
top choice unchanged), and later work used the native cached activation. The record of 24 parity checks in this report is kept,
but it cannot be extrapolated to strict equivalence on all inputs; the new version also reproduced the weak use at readout.

Status: completed a frozen-weight CPU forward pass, activation interventions, a backward-only pass and a source check.
There was no optimizer step, no change to the main-line training and no new playing-strength evaluation. The user asked for a deep explanation of why replacing the history has very little effect,
and why matched history did not beat mismatched history in the previous round of matches.

**The direct mechanism located: the Q/K selection of the private cross-attention is hard-saturated on the inputs tested,
the query direction barely changes with the current decision, and the readout mostly behaves as a very large near-constant.
History does enter the model, but changes in it rarely affect the final choice of play.** This does not mean the whole history encoder has stopped learning.
The training cause that first formed this weight geometry has not been uniquely identified, and it cannot all be attributed to filtered, the KV cache
or the historical CUDA fault.

## 1. Scope and identity

| Item | Configuration |
|---|---|
| Weights | main u184140, u195450; the same as in the DanLM / KV comparisons of that day |
| Newly collected input | u195450 self-play, 32 environments, 1,500 collection steps; 48 match IDs taken, 48 rows drawn uniformly from each match, 2,304 decisions in total |
| Valid history | 2,256 rows have a non-empty public prefix; 1,953 rows are in deal 1 or later; deal numbers cover 0-16 |
| Backward pass | 6 minibatches of 8 matches each; CPU math SDPA; PPO policy gradient with ratio=1 including a 0.03 entropy term, plus a separate outcome loss |
| Stratified intervention | From the existing 707 fixed positions, one row in every six per file, 121 in total; deal numbers 1, 3, 7, old content replaced at equal length, current input unchanged |
| Cache check | 12 newly collected positions x original/replaced history, 24 runs in total; covers deal 0 and three later deal-number ranges |
| Normalization intervention | An in-memory copy of u195450, with an identity-affine LayerNorm(16) added on each head's projected Q/K, with no weight updated |

"Newly collected" means the trajectories were regenerated with u195450; the diagnostic tool's seed 20261018 was reused.
This is not a new independent playing-strength test. Only decisions from completed rounds are drawn from each match, and there is no claim that all 48 matches were played to the end.

Weight SHA-256:

- u184140: `e50f2137ffeed8c85fe02c1bc41caaef1b798451d5b90cec039864d96b9492b0`
- u195450: `e4a3c989e01ca3f83665bca83c82897dc045e52bb20c5143a86fe27b1a9fd3c2`

The current main line is still width=128, 4 layers, 8 heads, `window=0`, `habit_view=full`,
`private_qk_norm=none`, with the add-then-normalize fusion. The checkpoints do not use the experimental branch's
Q/K normalization or split fusion. The next, belief and outcome auxiliary heads and the auxiliary response are all present.

## 2. No fault found in the KV / training pipeline

The `history_model.py`, `history_ppo.py` and `history_population.py` actually deployed on Velocity were fetched read-only, and all match the SHA-256 of u195450's embedded source seal.
The local `history_rollout.py`, `history_attention.py` and `history_inference.py` also match the seal.
The full digests and per-file hashes are in the [machine-readable record](data/history-root-cause-2026-11-12.json).

- The KV cache at collection time is an acceleration cache over a frozen rollout interval, while public events remain stored in the raw stream
  indexed by `(env, match)`. A new deal does not clear the earlier events of the same match; `window=0` does not truncate old deals.
- PPO's `minibatch_loss` calls `training_batch` and then runs `decision_states(None, ...)`,
  re-encoding from the raw tokens and keeping autograd. The rollout's detached KV is not fed into learning as an untrainable feature.
  Each decision masks future events according to its own prefix.
- The learner cache is cleared before learning, and the next rollout rebuilds it with the updated weights.
- In 24 cache / direct re-encoding checks on u195450, the probability difference for all candidates was **0**, and the top choices were all the same.
  The maximum floating-point encoding difference was `3.31e-6`. With a new stream under the same key, the cache rebuild count went from 1
  to 2. No case of "history changed but the old cache was not invalidated" was found.
- In the same 24 checks, the decision-state difference between the local default model and the deployed model downloaded from the remote was **0**.
  The model parameters were identical bit for bit. The optional local split fusion must not be mistaken for being enabled in the main line.
- Opponent snapshots are assigned per whole match, fixed and pinned; no case of swapping snapshots randomly each deal was found.
  The identity=0 learner seat is updated by PPO and is not frozen for a whole match.
- The deployed grad-enabled CUDA private attention explicitly uses math SDPA. The GPU was not actually run this time,
  so the CPU checks cannot be called a full-chain verification of the current GPU paged kernel.

So "the training fed KV" only says that history was available for computation, and does not guarantee the model learned to select and use it.

## 3. Weights and activations: hard saturation of the selector

The audit target is the **8 private cross-attention heads** that connect the private hand / current observation to the public history;
it does not claim every layer of the public Transformer shows the same problem. Scores were recomputed in FP64 from the actual FP32 Q/K;
both unmodified actors agree exactly with the native `decision_states`.

| Measurement | u184140 | u195450 |
|---|---:|---:|
| Fraction of head/decisions that are one-hot with non-empty history | 100% for each of 8 heads | 100% for each of 8 heads |
| Smallest top1-top2 score gap over all head/decisions | 231.37 nats | 125.23 nats |
| Range, across heads, of the median absolute top1 score | 7.96e5-3.91e7 | 6.69e5-3.83e7 |
| Range, across heads, of the median cross-decision Q cosine | 0.999793-0.999998 | 0.999836-0.999998 |
| Read-position retention when the batch-mean Q replaces the actual Q | 7 heads 100%, the other head 99.956% | 7 heads 100%, the other head 99.911% |
| Median private query norm (aggregated by minibatch) | 3440.90 | 3610.63 |
| Squared-energy share of the first singular direction of the Q projection matrix | 97.849% | 97.795% |
| Squared-energy share of the first singular direction of the K projection matrix | 90.202% | 89.854% |

For u195450 the first / second singular values of the Q projection are 236.48 / 20.17, and for K they are 198.39 / 37.83.
This is a highly single-directional query formed jointly by the weights and the actual inputs: it hardly changes its reading direction according to "what information this hand needs right now".
The large QK score gaps make the other positions underflow in the FP32 softmax, and the selection degenerates into a hard argmax.
Mathematically `dp_i/dz_j = p_i (delta_ij - p_j)`; with an exact one-hot, this local Jacobian is zero.

Across the 6 minibatches of this sample, the gradient norm of **every Q/K head** in both checkpoints is exactly **0** under both the policy loss and the outcome loss.
For u195450, V, out_proj, the encoder and the private-hand path
still have nonzero gradients, for example the median norms under the policy loss: V `0.01653`, out_proj `0.04937`,
encoder layer 0 `0.00271`, private MLP `0.33922`. So we cannot say the whole network "did not learn".

Nor can we say these Q/K parameters stayed still on all training samples: from u184140 to u195450 their relative parameter change is
**5.00% / 6.93%**, and the Adam second moment has not decayed to the numerical floor seen in the old u86800 diagnosis.
What was measured here is a severe local learning bottleneck under the current distribution, not a proof of zero gradient over the whole training trajectory.
Over the same period the relative parameter change of the four encoder layers is 18.4%-19.8%, V is 35.0%, and out_proj is 23.8%.

Most heads do now read old-deal positions: the fraction of landing points earlier than the current deal is 78.5%-83.0%;
the BOS fraction is only 0.044%-2.748%. The old u86800 conclusion that "7 heads read BOS" cannot be applied.
But with 48 decisions drawn per match, the median number of distinct absolute landing points per head is only 2-4.
The selected token itself has been through causal encoding and may contain information from before it; hard-selecting one token does not mean looking at only one card.

### Direct intervention check

A per-head LayerNorm was added to the projected Q/K, in a copy of u195450 only:

- On the 2,256 non-empty-history decisions, the one-hot fraction of all 8 heads dropped from 100% to **0%**.
- The Q/K policy gradients of all heads over all 6 batches became nonzero; the median total Q/K norms
  are `1.279e-5` / `1.988e-4` respectively.
- The Q direction is still almost identical; the range of median cosines is still 0.999835-0.999998.

This directly supports "scale causes saturation, and saturation blocks the selection gradient"; **it does not prove the model has learned to retrieve by position,
nor that normalization would improve playing strength**. There was no optimizer step, and the original actor's weight digest is the same before and after.

## 4. The history readout has mostly become a near-constant

On the 1,953 newly collected cross-deal decisions, for the readout vector after out_proj in u195450:

- Norm of the mean vector over all decisions: **1160.94**.
- Median norm of a single readout: **1161.14**.
- Median norm of a single readout minus the overall mean (the residual): **6.71**, 95th percentile **14.14**.

Projected by head into the final readout space:

| Head | Mean contribution vector norm | Median residual norm relative to its own mean |
|---|---|---|
| 0 | 463.01 | 2.33 |
| 4 | 385.60 | 1.58 |
| 6 | 287.54 | 1.56 |
| The other 5 | 0.59-2.92 | 0.82-3.76 |

The out_proj bias norm is only 25.26, so the near-constant comes mainly from the projected head outputs and cannot be attributed to
one huge bias parameter. The above is a geometric description of the sample, not a decomposition of each head's independent contribution to playing strength.

**Causal replacement: replace the history readout of all 1,953 decisions with one and the same mean vector, leaving the current observation and candidates unchanged.**
The top choice changes in only **4/1953**, with mean policy TV **0.1745%**, median **0.0297%**,
and 95th percentile **0.7978%**. Keeping a constant is not the same as removing the whole history path; what this verifies is that
these decisions depend very weakly on the part of the readout that "varies with the history".

In the equal-length old-history content replacement on 121 fixed positions, the stage-by-stage results for u195450 are:

| Quantity (mean of the relative change over positions) | Measurement |
|---|---:|
| Change in old-token encoding / norm of the original old encoding | 29.98% |
| Change in the readout after out_proj / norm of the original readout | 1.191% |
| Readout change / private query norm | 0.417% |
| Change in the attention_norm output after the addition / norm of the original output | 0.320% |
| Change in the final decision state / norm of the original state | 0.446% |
| Final policy TV | 0.3364%, top choice changed in 0/121 |

TV is defined as half the sum of absolute differences in probability over all legal actions. Relative norms at different layers are not in the same unit,
so they cannot be divided directly to get an "information loss percentage". But the encoding does change before and after replacement, while the final behavior changes very little.
This has not measured whether the current encoding keeps useful opponent-style labels, so the encoding change cannot be equated with understanding the opponent.

Amplifying the "readout difference vector caused by the replacement" by 4 times while keeping the original readout unchanged raises the policy TV from 0.3364% to
1.3480%, with the top choice changed in 4/121; setting the difference vector to 0 makes TV exactly 0.
This verifies that the measured policy difference passes through the readout path and that its magnitude is limited; this is not a model that can be deployed as a fix.
From these numbers alone the cause cannot be uniquely assigned to LayerNorm either; it should include the combined effects of the V representation, the output projection, the fusion and the policy head.

In the broader new sample, replacing old-deal content moves 94.35% of non-BOS head landing points, yet the policy changes the top choice in only
7/1953, with a median TV of 0.0468%. History is not strictly without influence; the model mostly does not turn it into
a stable, useful adjustment of the action.

## 5. Why this still happens when training has history

The following separates source facts from explanations that still need causal verification.

1. **The main line does not enable a scale constraint.** The private query is not normalized first, and the projected Q/K are not normalized either;
   the currently saved weights are already in the saturated geometry above. The math SDPA fixes the numerical backward problem but does not automatically
   reset the already learned huge Q/K and the near-constant readout into a useful retriever.
2. **The next prediction does not force the choice of play to use history.** In the deployed code the next loss attaches directly to the public encoding,
   with coefficient still 0.1; belief/outcome/response follow their own targets. The auxiliary predictions and the encoder can keep learning,
   while the final policy stays insensitive to history content. It has not been shown here that the next loss causes the degradation.
3. **The reward is truncated at the end of a round.** A later deal's PPO loss can learn to read earlier deals; but actions in earlier deals
   that deliberately probe to identify the opponent later get no GAE credit directly from later deals' rewards.
   This affects the objective of gathering information across deals; it does not mean the old tokens have no backward path.
4. **Filtered is not a long-term style-recognition curriculum.** The 16 archive members of the current checkpoint are
   u194656-u195424, only 26-794 updates from u195450, plus 4 recent versions.
   Behavior filtering uses 32 probe decisions and a TV threshold of 0.05, and prefers newer versions; it does not require that the style can only be
   recognized through cross-deal history, nor that there be a reproducible gain against that style. Whether the actual behavior is diverse enough still has to be
   measured separately, and cannot be asserted from version proximity alone.

The [October 15 history weight audit](private-attention-diagnosis-2026-10-15.en.md) already found severe saturation in early weights such as
u58528, earlier than the recorded large gradient-explosion window. The [October 17 training audit](history-training-audit-2026-10-17.en.md)
also distinguished the originally weak use from the extra damage during the fault period. This is a new measurement of u184140/u195450; the historical evidence does not support "only the recent filtered
created all the problems", nor does it suffice to uniquely explain why this optimization result formed in the first place.

## 6. What "mismatched history actually won" can tell us

In the [previous full matches](main-matched-history-2026-11-12.md),
matched history won 113/128 and mismatched won 117/128. The matched-minus-mismatched win-rate difference is -3.125pp, paired 95% interval
[-8.594, +2.344]pp; net level difference per deal is -0.1076, interval [-0.2233, +0.0133].
Neither of these establishes that "mismatched is stronger". The exploratory net-level-difference-per-match interval is indeed slightly below zero,
and this negative result cannot be deleted, but it is also affected by differences in match length, so it cannot prove that wrong opponent information has a general advantage.

The experiment's name also needs clarifying: "shuffled" means replacing the whole table's old tokens with the stored content of another opponent's match,
keeping the current length and the round/phase labels and choosing the donor by length; this includes one's own and the partner's old actions.
This is not a clean experiment that shuffles only the opponent identity, and it may produce incoherent history. The four test opponents are weaker than u195450,
and the matched group's win rate is already 88.28%; this cannot be extrapolated to the current training pool or to DanLM.

This result explains why changing the history usually has little effect: the varying readout plays a weak role in choosing plays. Small probability changes
still accumulate in a full match and change later positions, so winning more or less are both possible. It has not been shown whether those 4 extra net won matches
come from random fluctuation, some harmful dependence on history, or donor distribution bias.

## 7. Direction for acceptance in the next step (recommendation, not started)

Q/K normalization and independent fusion can be tested on an isolated branch; first confirm the gradients, the response of the query to changes in position, and
that effective history differences enter the decision, then verify with an opponent task supported by independent evidence of cross-deal decision value. The final acceptance should be
"correctly matched history beats mismatched / no history, and playing strength does not regress"; it must not rest only on the attention becoming softer or the gradients being nonzero.
The current experiments have not shown that any fix has restored the ability to adapt to opponents.

## 8. Reproduction and artifacts

Summary values, per-head saturation / gradients, weight changes, the 24 cache checks, the source seal and the raw file SHAs
are stored in [data/history-root-cause-2026-11-12.json](data/history-root-cause-2026-11-12.json).
The raw samples and diagnostic scripts are in `.work/history-root-cause-2026-11-12/` (available on this machine, git ignored):

- `sample.pt`, `audit/audit.json`, `audit/summary.md`: the newly collected sample and the multi-batch audit of the two checkpoints.
- `interventions.py/json`: layer-by-layer replacement on 121 positions and the optimizer-free Q/K normalization intervention.
- `readout_geometry.py`, `readout-geometry.json`: readout decomposition and constant substitution on the 1,953 cross-deal decisions.
- `final_checks.py`, `final-checks.json`, `configuration.json`: weight spectra / changes, cache / deployed-model consistency, configuration and identity.
- `deployed-history-{model,ppo,population}.py`: the deployed source fetched read-only, hash-matched to the checkpoint.
- `tests.log`: the relevant existing tests, **25 passed, 6 skipped**; the skipped ones need CUDA.

Main audit commands (project root):

```sh
PYTHONPATH=python:. .work/external/danlm-venv/bin/python -B -m eval.private_attention_audit \
  .work/danlm-main-2026-11-10/u184140.pt \
  .work/danlm-u195450-2026-11-12/u195450.pt \
  --sampler .work/danlm-u195450-2026-11-12/u195450.pt \
  --out .work/history-root-cause-2026-11-12/audit \
  --save-sample .work/history-root-cause-2026-11-12/sample.pt --threads 4

PYTHONPATH=python:. .work/external/danlm-venv/bin/python -m pytest -q \
  tests/test_private_attention_audit.py tests/test_history_training_signal.py \
  tests/test_history_inference.py tests/test_qknorm_history_swap.py
```
