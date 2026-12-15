[中文](learned-tribute-plan-2026-12-08.md) | **English**

# Plan (final): fold tribute and return tribute into mainline self-play training, and fix the simultaneity mechanism for double tribute / double return tribute (2026-12-08)

Written on December 8, 2026 (Toronto time). Status: **[plan, not executed]. Finalized after review by three parties (Gemini 4 Neon, Claude Fable 5.2, GPT-6.2 Astra xhigh); all engineering code (modules A/B/C) and the full local CPU/C++ acceptance have passed (to enable `--tribute-policy learned` at the next from-scratch training round and to run the GPU gate on a CUDA node); no new training is started, and the Borel 1 Lemma and Theorem runs on the cluster and CloudRift are not touched.**

## 1. One-sentence goal and decisions

Move **tribute and return tribute** from the fixed-rule `tribute_bot` into the Borel 1 mainline self-play PPO, learned from zero together with play at the **next from-scratch training round**; at the same time, from the engine through the training ledger, evaluation and online entry points, **fully fix the "simultaneity" implementation of the double-tribute and double-return-tribute rules**, eliminating same-phase ordering leaks and spurious time-step order.

Core design decisions (agreed by all three parties):
1. **Timing and scope**: do not touch the running Lemma and Theorem; every new training switch is off by default and old checkpoints stay fully compatible; the next from-scratch round turns on `--tribute-policy learned`, learning tribute and return tribute together.
2. **Network structure**: **100% shared main-model parameters and the same final scoring head**, with no dedicated exchange head (the input already contains the phase bit, role bit and the `Tribute=11`/`BackTribute=12` action-type bits, and the 4-round advisor has enough capacity to tell them apart; this avoids touching all 5 parallel forward implementations).
3. **Training loss and signal**: **keep the original PPO / GAE, with no weighting, no separate advantage normalization, and no whole-candidate Critic card-picking at the deal start**. The exchange step is step 0 of the deal and has the worst signal-to-noise ratio; weighting or separate normalization would amplify noise and pollute the shared trunk; instead, track the learning state with **separate monitoring metrics**.
4. **Rules and training simultaneity (mandatory hard requirement)**: under the Guandan rules, double tribute and double return tribute are both **chosen simultaneously and revealed simultaneously**, with no order. The engine, public event stream, training-trajectory GAE, DanLM evaluation, Botzone adapter and table web page must all respect simultaneity end to end.
5. **Zero-risk acceptance fallback**: before release, compare "learned exchange" against "switch back to the fixed rule" on the **same checkpoint**, by net level difference over 10,000 to 20,000 duplicate deals with exchanges; if it does not win, release can still switch back to the rule with one command, and the whole training round is not wasted.

## 2. Existing evidence base

- **Breakdown of Sketch u36000's 20,000 deals against DanLM** (2026-12-08, [data](data/exchange-split-2026-12-08/summary.json)): 11,123 deals without exchange `+0.218`, 8,877 deals with exchange `+0.177`, a difference of `−0.041 [−0.074, −0.009]`; the 3,213 deals with tribute between partners are low on all 5 checkpoints (`−0.032` to `−0.061`). (Note: the two groups of deals differ and the no-exchange group includes tribute refusal, and the 5 checkpoints share the same deals, so this serves to locate priorities, not as a direct promise of gain.)
- **Split-half re-check of the 119 real-play first screening** (2026-12-08, [raw data](data/back-return-2026-11-29/raw-rounds.jsonl.gz) · [original report](back-return-trial-2026-11-29.en.md)): splitting the 48 hidden hands in two and choosing a first place in each half, the two halves chose the same return card in only 23/119 deals (partner 12/55, opponent 11/64); with cross-validated scoring the advantage drops to zero (partner `−0.047 [−0.176, +0.085]`, opponent `−0.044 [−0.170, +0.092]`), which explains the root cause of the two earlier failed offline/rollout trial-learning attempts.
- **Architecture check conclusion**: `extract_cand_rank_weights` in `train/history_rank_encoder.py` naturally gives a single-point rank slot of weight 1 (including the big/small joker slots 13/14) for 1-card tribute/return-tribute candidates; `afterstate_features` in `train/history_candidates.py` is naturally usable for a single withheld card; the 8 exchange-flag bits at the end of the candidate (`146..154`) are visible only in the actor's private input and are zeroed in the public event stream.

## 3. Engineering change list (by module)

### Module A: C++ rules engine, Python bindings and rules document

Target files: `cpp/include/gd/state.h`, `cpp/src/state.cpp`, `cpp/src/encoder.cpp`, `cpp/src/env.cpp`, `python/bindings.cpp`, `docs/RULES.md`, `cpp/tests/`, `tests/`.

1. **Staged simultaneous settlement of double return tribute (`cpp/include/gd/state.h`, `cpp/src/state.cpp`)**
   - Add `std::array<int16_t, 2> back_tribute_cards{{-1, -1}};` to `RoundState` (keeping `std::is_trivially_copyable_v<RoundState>`, and including it in `RoundState::hash()`).
   - Change `Engine::apply_back_tribute` to be symmetric with `Engine::apply_tribute`: stage the current returner's `back_tribute_cards[r.tribute_step]`; if a second returner in a double return tribute has not yet chosen, only advance `tribute_step` and `to_move`, **without moving cards or appending to `tribute_moves`**.
   - After all returners in this phase have chosen, **in one step** remove/add hand cards in a fixed order, append all `TributeMove{..., back=true}`, and then switch to `Phase::Play`.
   - Keep the contract of at most 1 pending decision row per environment per vector step in `VecEnv` (satisfying the per-round summary (每局摘要) constraint `one_decision_per_stream`), but the two simultaneous actors see exactly the same pre-phase public position.
2. **Simultaneous reveal in the public event stream and `cards_left` out-of-range protection (`cpp/src/env.cpp`, `python/bindings.cpp`)**
   - **Do not encode the first event early and send it later**: when a double return tribute has just received its tribute cards, the hand holds 28 cards, and encoding early would read `cards_left = 28`, while the `cards_left` encoding width in `python/bindings.cpp` holds only `0..27`, so writing it directly would go out of range.
   - Correct approach: in `VecEnv::Impl`, stage the first `(seat, action, forced)` of a double tribute/double return tribute; only after the whole phase has been settled and the cards moved, encode both together from the **post-settlement `RoundState`** in a fixed public seat order (the canonical seat order of `tribute_payers[0..1]` or `tribute_receivers[0..1]`, which must agree on both sides and not depend on the order of receipt) and push the two `PublicActionEvent`s (at that point both double-tribute payers hold 26 cards and both double-return-tribute returners hold 27).
   - Add a `cards_left` range check (`0..27`) where `python/bindings.cpp` writes public events, throwing an error directly when out of range.
   - Also confirm that `eval/history_policy.py` and other independent event recorders obey "broadcast after the same phase completes" in single-environment replay.
3. **Fill in the `to_partner` flag in the tribute phase (`cpp/src/encoder.cpp`)**
   - `cpp/src/encoder.cpp:200` currently iterates only over the already written `r.tribute_moves` to compute `kObsRoles + 5`, so during `Phase::Tribute` this bit is always 0, and in a single-game evaluation the last finisher cannot tell whether the 1st finisher is a partner or an opponent.
   - Fix: during `Phase::Tribute`, additionally check `r.tribute_payers[k] == seat` and `r.tribute_receivers[k] == partner_of(seat)` (in a single tribute `open_tribute` has already filled in `tribute_receivers[0] = banker`; in a double tribute both receivers are opponents, `tribute_receivers` is `-1`, and the bit stays 0). Play-phase semantics are unchanged.
4. **Rules document and engine unit tests (`docs/RULES.md`, `cpp/tests/`, `tests/`)**
   - State explicitly in `docs/RULES.md` §9.2 that double tribute and double return tribute are **chosen simultaneously and revealed together once chosen**, and add test vectors in §12.
   - Add engine and encoding unit tests: fix the double-tribute card faces and change the tribute card / return card the first player withholds, asserting that the second player's `obs`, `legal_actions` and public event stream prefix are **unchanged bit for bit**; assert that `kObsRoles + 5 == 1` for a single tribute to the partner in `Phase::Tribute` and `0` for a double tribute / tribute to an opponent; assert that `cards_left` is legal and `RoundState` is still trivially copyable.

> **Isolation from running jobs**: Lemma and Theorem on the cluster and CloudRift run on their own already-packaged independent source copies and are not affected by later engine commits in this repository; if there is a local need to resume an old-engine checkpoint with the new source, `--allow-engine-change` applies only to patches that do not change play dynamics.

### Module B: training pipeline, simultaneous GAE and monitoring

Target files: `train/history_config.py`, `train/history_model.py`, `train/history_rollout.py`, `train/advantages.py`, `train/history_response.py`, `train/history_ppo.py`, `tests/test_history_*.py`.

1. **Configuration switch and checkpoint metadata (`train/history_config.py`, `train/history_model.py`)**
   - `HistoryPPOConfig` gains `tribute_policy: str = "heuristic"` (CLI `--tribute-policy heuristic|learned`, default `"heuristic"`, keeping all old scripts and old checkpoints unchanged).
   - `REWARD_SEMANTICS` / the run manifest and the checkpoint `config["tribute_policy"]` record `"heuristic"` or `"learned"` accurately; `RESUME_OVERRIDES` **does not allow** switching `heuristic` to `learned` midway (to prevent a half-way mess ruining training).
2. **Sampler and forced single-candidate filtering (`train/history_rollout.py`)**
   - When `tribute_policy == "learned"`:
     - The learner and the frozen old-snapshot opponents (`rows.acting` of `_read_rows` and the `play` mask of `_plan`) run the policy forward for both `Phase::Tribute` and `Phase::BackTribute`.
     - **Skip forced single-candidate exchanges**: exchange rows with `counts == 1` directly execute `choice = 0` (entering the public stream) and are **not written into the learner's policy training rows** (to avoid zero-gradient empty rows polluting entropy and sample statistics, consistent with the forced-pass semantics).
     - Also handle the old-snapshot merged forward (`history_snapshot_batch.py`), the KV cache and the per-round summary path, confirming there are no assertion or slicing conflicts when exchange rows and play rows are mixed in one vector step.
3. **Simultaneous timeline and GAE for double tribute / double return tribute (`train/history_rollout.py`, `train/advantages.py`)**
   - **Key correction**: the two players of a double tribute are partners, and so are the two players of a double return tribute. If both are learners, they must not be chained into two adjacent steps of a trajectory by internal receipt order (otherwise the one received first is multiplied by an extra `gamma * lam`, and also uses the `V` of the simultaneously acting partner as its own next step).
   - **Approach**: in `SequenceRolloutBuffer`, record a time slot for each row (or `sim_group`: `Tribute` or `BackTribute` rows under the same `(env, team, round, phase)` share one time-step index `t`).
   - For the two simultaneous rows sharing one time step, `compute_gae` / `finalize`:
     - The next real time step `next_t` is **the first row after this simultaneous phase in the same team trajectory** (if the deal has no later learner row after this phase, terminate directly and attach the terminal reward);
     - Each simultaneous actor at the same time step keeps its own action, probability and pre-action value baseline `V(s_i)`, and computes its own TD residual and GAE from the value and subsequent advantage `A_{next_t}` of the same `next_t`:
       $$\delta_i = r_t + \gamma V(s_{\text{next\_t}}) - V(s_i), \qquad A_i = \delta_i + \gamma \lambda A_{\text{next\_t}}$$
       and set `returns_i = A_i + V(s_i)`;
     - If a later step looks back at this simultaneous step, it sees only the step `t` (and in a deal the exchange is always at the very start, with no earlier step; if a double tribute were followed by a double return tribute with the same team acting in both phases (in practice, in a double-down only the losing side pays tribute and the winning side returns it, so one team never both double-pays and double-returns), the implementation still supports any consecutive simultaneous steps generically: the merged value/subsequent propagation of a simultaneous step is defined by average or by a single point, guaranteeing strict symmetry when the receipt order is reversed).
   - **Invariance**: reversing the internal receipt order of the two same-team learners in a double tribute or double return tribute gives each seat **bit-for-bit identical** `advantage` and `returns`.
4. **Strictly filter exchange rows out of the auxiliary prediction heads (`train/history_response.py`, `train/history_ppo.py`)**
   - The `response` and `lead` auxiliary heads **before generating labels** first select the play rows by `phase == PLAY_PHASE`, and construct labels, compute losses and accuracy only for play rows;
   - Handle properly the extreme small-batch case where the number of play rows is 0 (return a zero scalar loss without error and without producing NaN).
   - Check how the three auxiliary heads `belief`, `outcome` and `next` behave on exchange rows:
     - `belief` / `outcome`: predict the three hidden hands and the end-of-deal outcome, which are clearly defined on exchange rows (or confirm whether they are computed only in `PLAY_PHASE`, which must be stated explicitly and tested);
     - `next`: acts on the public-history stream token sequence, independent of the decision-row phase, and stays unchanged.
5. **Exchange-specific monitoring metrics (`train/history_ppo.py`)**
   - The PPO loss is unchanged; only exchange observation items are added to the update metrics, reported in 4 groups (tribute-partner / tribute-opponent / return tribute-partner / return tribute-opponent), all **counting only multi-candidate (`counts > 1`) samples**:
     - number of samples;
     - normalized policy entropy `H / ln(K)`;
     - agreement rate between the greedy first choice and the fixed rule `tribute_bot`;
     - advantage mean and standard deviation.

### Module C: evaluation, Botzone and table web page adaptation

Target files: `eval/history_policy.py`, `eval/policies.py`, `eval/batched.py`, `eval/tribute.py`, `eval/duplicate.py`, `eval/danlm/arena.py`, `eval/danlm/pure.py`, `eval/botzone/bot.py`, `eval/botzone/mirror.py`, `eval/botzone/pyengine.py`, `eval/botzone/numpy_actor.py`, `play/server.py` and their tests.

1. **Unified evaluation switch and same-checkpoint A/B capability (`eval/history_policy.py`, `eval/policies.py`, `eval/batched.py`, `eval/tribute.py`)**
   - When loading a history checkpoint, respect `config["tribute_policy"]` (`"learned"` or `"heuristic"`) by default, and also provide an explicit override parameter (such as `tribute_policy="heuristic"` / `"learned"`), supporting **same-checkpoint self-comparison: learned exchange vs switching back to the fixed rule**.
   - Make sure `eval/tribute.py` (and its CLI) supports duplicate paired evaluation, with the previous deal's ranking, for `HistoryPolicy` (no longer limited to the old MLP `ModelPolicy`), and outputs: the number of deals in which an exchange actually occurred, the number of multi-candidate decisions, the number of deals that differ from the rule's choice, the overall net level difference with interval, the net level difference with interval for the **partner single-tribute subgroup**, and a check of play strength on no-exchange deals.
2. **Fix the double-return-tribute leak in DanLM evaluation (`eval/danlm/arena.py`, `eval/danlm/pure.py`)**
   - During double tribute and double return tribute, both sides must decide from **the same exchange record already public before the phase started**; it is forbidden to put the first return card into the history record before passing it to the second returner.
   - Both DanLM evaluation setups (`arena.py` and `pure.py`) support `HistoryPolicy` using the learned tribute/return-tribute policy (including the `tribute_policy` override).
3. **Botzone adaptation and masking (`eval/botzone/`)**
   - `bot.py` / `mirror.py` / `pyengine.py`: when the platform judge's request contains another already-submitted card from the same phase, mask it proactively so that it does not enter the model's observation or the public history stream; cards that `mirror.py` fills in for replay must not enter the actor input.
   - `numpy_actor.py` / `pack.py`: when the checkpoint carries `tribute_policy: learned`, support calling the model to pick cards in the exchange phase (keeping the existing architecture gate unchanged; the NumPy export of the 4-round advisor / 15-rank front end / per-round summary is still tracked separately and not forced into this change).
4. **Browser table web page (`play/server.py`)**
   - Read the engine's post-settlement `tribute_moves` directly to show the payment and receipt record, no longer guessing the receiver from the difference between hands before and after (removing the defect of guessing the wrong receiver when two people return the same card face);
   - When the loaded checkpoint has `tribute_policy == "learned"`, AI seats and AI hints use the model's choice in the exchange phase.

## 4. Two hard gates before training and acceptance criteria

### Engineering gates (all written into pytest / C++ unit tests, must be green before merging)
1. **Simultaneous Invisibility Gate**: in double-tribute and double-return-tribute scenarios, changing the card the partner withholds leaves the other simultaneous actor's observation tensor `obs`, legal candidates `cand`, public history prefix and model scoring logits (both cached and uncached paths) **unchanged bit for bit**.
2. **Order-Invariance Gate**: in double-tribute and double-return-tribute scenarios, reversing the engine's internal receipt order of the two same-team learners gives **identical** `advantage` and `returns` for the two seats.
3. **Regression gate**: `./scripts/check.sh` all green (C++ unit tests, oracle cross-check, full pytest, fuzz, docs check); under the default `--tribute-policy heuristic`, loading and forward behaviour of old checkpoints are completely unchanged.

### Strength acceptance criteria after the next training round (to be run after later training)
- **Main acceptance**: on 10,000 to 20,000 new duplicate deals with exchanges, for the same checkpoint, the paired net level difference of `learned` vs `heuristic` exchange is positive and the lower bound of the 95% interval is > 0; report the **partner single-tribute** subgroup separately.
- **No-regression acceptance**: on no-exchange deals, check against the same fixed opponent (DanLM) that play strength has not regressed because of the shared trunk.
- **Release fallback**: if `learned` fails to exceed `heuristic` stably, switch back to the fixed rule at release through `tribute_policy="heuristic"`, so the whole round of play training is not wasted.
