[中文](transformer-inventory-2026-09-25-zh.md) | **English**

# Transformer policy arm: first-step inventory (2026-09-25)

Status: read-only inventory; no code changed and no training started. The purpose is to answer "what can be reused directly, what must be written new,
and what must be decided first", paving the way for the second step (offline trial run) and the fourth step (RL three arms). The decisions themselves are recorded in
`docs/DESIGN.md` 7.2 and 7.3 and `docs/archive/STAGE_C_TODO.md` C5 and C8; this document does not repeat the reasoning.

Agreed target model: the public event stream (one token per play, with the whole match uncompressed) is encoded by a causal Transformer,
and private information such as the player's own hand acts as a query that cross-attends to it, producing a state vector; the state vector feeds the existing
scoring head and auxiliary heads. "Guessing the opponent's next play" is an auxiliary loss that can be switched on or off. For the policy head, two variants are compared: a fixed vocabulary and candidate scoring.

## 1. What can be reused directly

| Component | Location | Current state | What is missing |
|---|---|---|---|
| Transformer with public stream + private query | `train/belief_model.py` `HistoryBelief` | Causal mask, padding, BOS, the private query's cross-attention and FF blocks all exist, 6 unit tests | No deal-number embedding; positional encoding is fixed sinusoidal; the only output head guesses hidden cards |
| Single-environment KV cache | `train/history_cache.py` | Appends token by token, each prefix matches the full-sequence forward, 7 tests | Batch fixed at 1; `clear()` every deal; refuses to serve once the weights change |
| Public event stream | `VecEnv(log_public_actions=True)` + `drain_public_actions()` | Every play, pass, forced pass and tribute has an event, carrying env, match, round, seat, phase, encoded action, remaining card count and the forced bit; ordered within each environment, and what `drain` returns after `pending()` is the complete prefix of every pending decision | PPO never turns this switch on; there is no "end of deal" event and no end-of-deal reveal of cards |
| Whole-match environment | `cpp/src/env.cpp` `advance()` | One environment slot plays a whole match automatically and then starts the next; a change in `match_id` is the stream boundary; nobody calls `fork`, and `reset` is only used at initialization | None |
| Token encoding | `train/logs.py` `public_token`, 186 dimensions | Seat one-hot, 154-dim action, remaining-count one-hot | No deal number, phase or forced bit |
| Abstract action vocabulary | `cpp/include/gd/action.h` `kNumAbstract = 393`, `Action.abstract_id` already bound to Python | Type + main value + bomb size + full-house pair bucket + straight-flush suit | No reverse mapping from abstract action to concrete cards; `DecisionBatch` has no abstract id per candidate |
| Entry point for the state vector | `GuandanModel.score_candidates(..., state=None)`, `StageBPolicy.logits(..., state=None)` | Already allows an externally computed state vector to be scored | The scoring head, auxiliary heads and the weight slicing in `_score_static_candidates` all take `state_width`, so the new tower's output width must either match or this one constant must change |
| Offline data | `.work/belief-styled/collect-100k-m1`, schema 2 | 100,000 deals, 5.55 million decisions, from the real M1; each deal carries `match_id` and `round_index`, so cross-deal streams can be reassembled offline | None |

In canonical mode `wild_usage = minimal` makes the wild-card usage of every abstract action uniquely determined by the hand,
so the 393 ids need not be multiplied by the number of wild cards.

## 2. What must be written new, ordered by effort

1. **Sequence recomputation in the rollout buffer and learner. The biggest piece.** Today every row stores only obs, hidden, candidates,
   choice, logp and so on, rows are shuffled independently, with no `match_id`, `round_index` or prefix position, and no token storage.
   For PPO to recompute the state vector over multiple epochs, the token stream must be stored per (env, match), each row records a prefix position,
   and the learner runs the stream encoding once per match and then picks by position. `train/rollout_buffer.py`, and `minibatch_loss` and `policy_terms` in `train/ppo.py`
   all need changes.
2. **Evaluation hooks. This is a blocker, not a nicety.** `eval/duplicate.py`, `eval/danlm/arena.py` and
   `eval/arena.py` each give the policy one position at a time, and the opponent's moves are applied directly through `engine.apply` without the policy
   knowing. A model with a stream gets no history in these places. A policy type that can see every applied move must be added to `eval/policies.py`,
   and all three evaluation entry points must call it; `load_policy` currently only recognizes the three stages dmc, a2 and ppo.
3. **Batched KV cache, or simply recompute the prefix at every step.** The actor reloads the weights at every `collect_once`, so the cache must
   be rebuilt from stored tokens, once per update. Whether to cache or recompute is decided by the throughput measurement in the third step, and is not settled here.
4. **Token layout.** Add the deal number (embedding or one-hot), phase and forced bit. The number 186 is pinned by the `history_cache` input check and several belief tests,
   beyond `tests/test_encoder_golden.py`; changing it means changing them together.
5. **Put each candidate's abstract id into `DecisionBatch`.** A small C++ addition that does not change the rules. The Python side can read type, main value, bomb size and wild-card count from the candidate's 154 dimensions,
   but the full-house pair bucket and the straight-flush suit must be re-derived, so it is better for the engine to provide them.
6. **How to pick concrete cards for an abstract action.** The engine only enumerates, with no reverse mapping. The same abstract action in canonical mode
   can still have several variants, differing in which straight-flush-related suits are kept. The only existing precedent is the `tribute_bot`
   rule "avoid straight-flush-related cards". We suggest using exactly this: among the variants, pick the one that uses the fewest straight-flush-related cards. This changes
   canonical generation, and under CLAUDE.md item 6 a test vector must first be added to RULES.md before implementing.
7. **NTP auxiliary head.** The label is the abstract id of the next non-forced event in the stream, scored separately per seat.
   The forced bit is in the event but not in the token today, which goes back to item 4.

## 3. What must be decided first

- **What to do about league opponents.** The public stream is identical for all four players, but the encoding depends on the weights, so every Transformer opponent needs its own cache.
  For the first arm we suggest keeping all league opponents as MLP checkpoints and putting Transformer snapshots into the league later.
- **What removing the top-32 pruning affects.** The pruning is not just the candidate set: `ref_log_probs`, the KL regularization in `cached_reference_kl`,
  and the frozen reference forward shared by opponents and the learner are all built on it. A fixed-vocabulary head needs no pruning by nature,
  but the KL term needs a separate decision; one cannot just delete the candidate set.
- **The tribute phase.** Leave the existing path untouched. Under heuristic tribute, the learner's rows are play-phase rows only anyway.
- **The critic stays as is.** It is an independent MLP over obs plus hidden cards and shares no parameters.
- **End-of-deal card-reveal token.** It is in the C8 design, but the engine has no such event today and does not expose the remaining hand to Python. Having it
  means a new C++ event; the first arm can do without it.
- **Engine source digest.** `engine_source_digest` hashes `config.h` and the encoder, so any C++ change makes the
  old belief and memory experiments fail validation. This is a consequence, not an obstacle, but it must be stated in the report.

## 4. A latent hazard found in passing

In `cpp/src/movegen.cpp`, `drop_duplicates` ignores `fh_pair_rank` when comparing, and the sort is unstable. With
three X plus two wild cards in hand, XXXWW is generated once for every pair bucket, and after deduplication which pair bucket survives is arbitrary,
so its abstract id is arbitrary too. It has no effect now because nobody uses abstract ids; once a fixed vocabulary is in use it is a real bug. Also,
`gd.abstract_id(tuple)` gives the wrong id for a full house (it passes -1 for the pair bucket); do not use it.

## 5. What the second step can do right now

It needs no C++ changes and can start locally:

- Use `collect-100k-m1` to assemble the tokens of each deal into cross-deal streams by (env, match), adding a deal-number column on the Python side.
- For NTP labels use the next token's type, main value and bomb size columns; a minimal vocabulary of 194 entries is enough, with no pair bucket or suit needed.
- On the same data train three things: the flat control, the pure black-box Transformer (fitting only M1's decisions), and the Transformer plus NTP.
  Then swap the policy head for a fixed vocabulary and run again. Check whether the loss curves look normal, whether the mask leaks, and which of the two heads fits better.
- A subsample can run on the Mac; the full probe on 100,000 deals needs one card for a few GPU hours.

The third step's throughput measurement and the fourth step's three arms both require renting a card first.
