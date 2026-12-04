# Python API of the `gd` package

The pybind11 module is `gd._gd_core`; `python/gd/__init__.py` re-exports it.
The suites in `tests/` are the specification: whatever makes them pass is right.
Checked against the built module on November 29, 2026.

## Oracle-shaped free functions

These mirror `oracle/gd_reference.py` exactly in argument and return shape so
that the cross-check tests can compare with `==`. Types are the oracle's
strings: `Single Pair Triple FullHouse Straight Tube Plate Bomb StraightFlush
JokerBomb Pass`. A key is an `int`, except for `Bomb` where it is the tuple
`(size, power)`.

```python
gd.card_id("HT") -> int                      # -1 when unparsable
gd.card_str(8) -> "ST"
gd.cards("S3 D3 H7") -> list[int]
gd.power(rank: int, level: int) -> int
gd.interpret(cards: Sequence[int], level: int) -> set[tuple[str, int | tuple]]
gd.best_readings(cards: Sequence[int], level: int) -> set[tuple[str, int | tuple]]
gd.beats(cand: tuple[str, key], top: tuple[str, key] | None) -> bool
gd.legal_actions(hand: Sequence[int], level: int,
                 top: tuple[str, key] | None,
                 canonical: bool = False) -> set[tuple[str, key, tuple[int, ...]]]
gd.abstract_id(action_or_reading) -> int
gd.abstract_action_count() -> int            # 393
gd.tribute_choices(hand, level) -> set[int]
gd.back_tribute_choices(hand, level) -> set[int]
gd.choose_visible_tribute(hand, level, back, to_partner, selectable) -> int
gd.is_legal(hand, level, top, action) -> bool        # gd.Action or (type, key, cards)
gd.level_gain(order) -> (team, gain)                 # order: seats by finish position
gd.promote(level, gain) -> int                       # rank index, capped at A (12)
gd.end_of_round(levels, fails, owner, round_level, order,
                rules=gd.RuleConfig.house())
    -> (levels, fails, next_owner, match_winner)     # owner and winner may be None
```

`legal_actions`, `is_legal`, `tribute_choices` and `back_tribute_choices` always
use the `house` rules. `canonical` selects `ActionConfig()` instead of
`ActionConfig.full()`; the two are equal today
([MOVEGEN_SPEC.md](MOVEGEN_SPEC.md#optional-action-reductions)), so both values
return the same set.

## Object API used by training

```python
gd.RuleConfig()          # same as .house(); also .ogd() and .botzone()
gd.WildUsage             # .Minimal, .All
gd.TributeTie            # .Upstream, .LastFinisher, .Downstream
gd.Phase                 # Deal 0, Tribute 1, BackTribute 2, Play 3, RoundEnd 4, MatchEnd 5
gd.ActionConfig()        # .prune_dominated_readings (default False), .suit_dedup (default False), .wild_usage (default All); .full() classmethod
gd.Action                # .type (str) .key .bomb_size .wilds .fh_pair_rank .cards (list[int]) .abstract_id .is_pass .as_tuple()
gd.DealSpec              # .hands (4 lists) .level .team_levels .fails .owner .leader .prev_order
gd.MatchState            # see the table below
gd.Engine(rules=gd.RuleConfig.house(), actions=gd.ActionConfig())
gd.VecEnv(num_envs, num_threads=1, seed=0, rules=gd.RuleConfig.house(),
          actions=gd.ActionConfig(), encode=True,
          log_public_actions=False, log_env_limit=-1, stop_at_round_end=False)
```

The `RuleConfig` fields Python can read and write are `tribute_tie`,
`tribute_between_partners`, `back_tribute_level_cards`, `back_tribute_fallback`,
`full_house_joker_pair`, `pure_wild_declarations`, `a_fail_on_loss`,
`a_fail_limit`, `a_fail_reset_level`, `first_leader`, `fixed_first_leader`,
`pass_a_requires_owner` and `shuffle_limit`. `first_leader` takes
`gd.FirstLeader.Random` (the default, RULES O6) or `gd.FirstLeader.Fixed`, which
makes seat `fixed_first_leader` lead round 1 of `new_match`; it is meant for
tests and replays. The last two are never read by the engine and are to be
removed at the next engine change (owner decision, 2026-11-29). The other fields of `cpp/include/gd/config.h` are reachable only through the three
profile constructors. Values per profile and the `DealSpec` defaults are in
[STATE_SPEC.md](STATE_SPEC.md); what the wild-card and tribute fields do to the
candidate list is in [MOVEGEN_SPEC.md](MOVEGEN_SPEC.md).

| `MatchState` | What |
|---|---|
| `levels`, `fails`, `owner`, `round_index`, `winner` | Match bookkeeping; -1 means none |
| `phase`, `level`, `to_move`, `order` | Round phase, round level, seat to act, seats by finish position (-1 padded) |
| `top_is_open` | True when the seat to move leads |
| `hand(seat)`, `played(seat)` | Card ids, full information |
| `observation(seat, rules=house)` | float32 `[OBS_DIM]`; pass the rules the match uses |
| `hash()` | Platform-independent state hash ([coverage](STATE_SPEC.md#hashing-and-serialization)) |
| `serialize()`, `MatchState.deserialize(blob)` | Raw bytes of this build, checked by length only ([contract](STATE_SPEC.md#hashing-and-serialization)) |
| `determinize_uniform(observer, seed)` | Copy with the unseen cards reshuffled among the other seats, consistent with public information |
| `determinize_weighted(observer, seed, weights)` | The same with 162 weights, `weights[(r - 1) * 54 + card]` for the seat `r` places after the observer |

| `Engine` | What |
|---|---|
| `new_match(state, seed)` | Start a match in place |
| `set_deal(state, deal)` | Start from a `DealSpec` |
| `begin_round(state)` | Deal and open the next round, tribute included |
| `legal_actions(state)` | `list[Action]` for the seat to move, in any phase |
| `apply(state, action)` | Apply one action and resolve forced passes |
| `needs_decision(state)` | True in the tribute, back-tribute and play phases |
| `end_round(state)` | Close the round, update the match, return a `RoundResult` |
| `auto_pass` | Read/write; False asks seats whose only play is pass |
| `encode_action(action, state, seat)` | float32 `[ACT_DIM]` |
| `greedy(state, seed=0)`, `styled(state, style, seed=0)` | Candidate index chosen by the heuristic players |

| Module constants | What |
|---|---|
| `OBS_DIM` 1849, `ACT_DIM` 154, `NUM_ABSTRACT` 393, `STYLE_DIM` 18 | Sizes |
| `ACT_CARDS1`, `ACT_CARDS2`, `ACT_TYPE`, `ACT_KEY`, `ACT_BOMB_SIZE`, `ACT_WILDS`, `ACT_TRIBUTE_FLAGS` | Start of each action block |
| `OBS_OWN_HAND`, `OBS_UNSEEN`, `OBS_PLAYED`, `OBS_CARDS_LEFT`, `OBS_FINISH_STATUS`, `OBS_LEVELS`, `OBS_WILD_HELD`, `OBS_WILD_UNSEEN`, `OBS_WILD_FLAGS`, `OBS_TRICK_TOP`, `OBS_TRICK_HOLDER`, `OBS_TRICK_PASSES`, `OBS_TRICK_LEADING`, `OBS_LAST_ACTION`, `OBS_PHASE`, `OBS_ROLES`, `OBS_TRIBUTE`, `OBS_KNOWN_HOLDINGS` | Start of each observation block; contents in `cpp/include/gd/encoder.h` |

`VecEnv` follows DESIGN.md 5.3:

```python
env = gd.VecEnv(num_envs=64, num_threads=4, seed=1)
env.reset()                   # or reset(deals) with a list[DealSpec], or reset(match_seeds=[...])
b = env.pending()             # DecisionBatch
b.rows       -> int B
b.obs        -> np.ndarray [B, gd.OBS_DIM]  float32, aliases engine memory
b.cand       -> np.ndarray [sum_k, gd.ACT_DIM] float32
b.offsets    -> np.ndarray [B + 1] int32
b.env_id, b.seat, b.phase -> np.ndarray [B] int32
b.round_index, b.greedy_choice -> np.ndarray [B] int32
b.styled_choice -> np.ndarray [B] int32
b.match_id   -> np.ndarray [B] int64
b.hidden_counts -> np.ndarray [B, 3, 54] uint8
env.step(choices)             # np.ndarray [B] int32, one index per pending row
env.drain_finished_rounds()   # list[RoundResult]
env.drain_public_actions()    # list[PublicActionEvent], only when logging enabled
env.drain_public_batch()      # owned public-token arrays, same event queue
env.row_actions(row)          # list[Action] of a pending row, after pending()
env.set_styles(styles)        # np.ndarray [num_envs, 4, gd.STYLE_DIM] float32
env.clear_styles()
env.fork(env_id, copies)      # list[int] of new env ids
env.load(states)              # replace all slots by a list[MatchState]
env.idle_count()              # environments idle after their round (stop_at_round_end)
env.drain_public_arrays()     # same event queue as a 7-tuple of arrays
env.num_envs
```

`match_seeds` takes one seed per slot and excludes `deals`. With
`stop_at_round_end=True` an environment reports its `RoundResult` and then leaves
`pending()` until the next `reset` or `load`. `load` sets the slot count to
`len(states)`, clears styles, restarts match ids at zero and empties the logs;
search branches use it.

`hidden_counts` contains the actual remaining hand counts of relative seats
`+1` (LHO), `+2` (partner), and `+3` (RHO), in card-id order. These are
**privileged training targets**, never policy inputs. `obs` remains limited to
the acting player's hand and public information. `greedy_choice` is a local
candidate index from the in-engine greedy player, including the tribute
heuristic. Reading it does not advance any environment RNG.

## Styled heuristic opponents

`gd.STYLE_DIM` is the width of the continuous style vector that drives
`styled_bot` (built for milestone M2, [record](archive/M2_TODO.md)). Styles are sampled parameters,
not a fixed list of bots. The slot layout, with `T = 13` play types in the
order of the engine's `Type` enum:

| Slot | Constant | Name | Range | Neutral |
|---|---|---|---|---|
| 0 | `gd.STYLE_BOMB_THRESHOLD` | bomb-early threshold | `[0, 1]` | 1 |
| 1 .. 13 | `gd.STYLE_TYPE_PREF + int(type)` | per-play-type log-weight when leading | any | 0 |
| 14 | `gd.STYLE_FOLLOW_AGGRESSION` | follow aggressiveness | `[0, 1]` | 0 |
| 15 | `gd.STYLE_LEAD_HIGH_BIAS` | lead high/low bias | `[-1, 1]` | 0 |
| 16 | `gd.STYLE_PARTNER_WEIGHT` | partner cooperation | `[0, 1]` | 1 |
| 17 | `gd.STYLE_TEMPERATURE` | sampling temperature | `>= 0` | 0 |

`StyleParams.neutral()` reproduces `greedy_bot` exactly. The `Pass`, `Tribute`
and `BackTribute` preference slots exist only so that the block is indexed by
the enum; the bot never reads them, and tribute phases always delegate to the
tribute heuristic, so styles do not affect tribute.

```python
gd.StyleParams()                      # all zeros
gd.StyleParams.neutral()              # greedy-equivalent
gd.StyleParams.from_array(values)     # float32 [STYLE_DIM]
p.to_array() -> np.ndarray [STYLE_DIM] float32   # an owned copy
p.v          -> np.ndarray [STYLE_DIM] float32   # a writable view of p
p.bomb_threshold, p.follow_aggression, p.lead_high_bias,
p.partner_weight, p.temperature                  # readable and writable
p.type_pref("Straight"), p.set_type_pref("Straight", 1.0)
engine.styled(state, style, seed=0) -> int       # like engine.greedy
```

`VecEnv.set_styles` takes a C-contiguous float32 array shaped
`[num_envs, 4, gd.STYLE_DIM]`, indexed by environment and absolute seat, and
copies it into storage the environment owns. `DecisionBatch.styled_choice` is
then that seat's styled choice; with no styles set, or after
`clear_styles()`, it equals `greedy_choice` on every row. Forked slots inherit
the style rows of their source environment. Sampling at a non-zero temperature
uses a per-environment stream derived from the environment seed, so a run is
reproducible from its seed and action sequence, and reading a batch never
advances the shuffle RNG.

The observation's known-holdings block has one bit per card and other seat for
cards publicly known to be in that hand: tribute and back-tribute transfers and
the red jokers shown at an anti-tribute, minus what was played since. The rule is
in [STATE_SPEC.md](STATE_SPEC.md#publicly-known-holdings). Its corrections kept
the layout and dimensions: archived checkpoints load unchanged, but their inputs
can differ in tribute and anti-tribute rounds from the ones they were trained on.

All `DecisionBatch` arrays are read-only views backed by ordinary CPU memory.
The batch keeps its environment alive, but its views must be copied before the next
`pending()`, `step()`, `reset()`, or `fork()`. This memory is **not CUDA-pinned**;
CUDA learners explicitly copy into pinned staging tensors when using
asynchronous transfers. With `encode=False`, `obs` and `cand` have shapes
`[0, OBS_DIM]` and `[0, ACT_DIM]`; metadata and private labels are still present.

Call `reset()` before `pending()`, and call `pending()` before each `step()`.
Choices must be a contiguous, one-dimensional NumPy `int32` array of exactly
`B` valid local candidate indices. Invalid input raises an exception before
any environment advances. Reusing a consumed batch, malformed deal fields,
invalid environment/row indices, and negative fork counts are rejected.
`fork()` adds slots and invalidates the old pending batch; call `pending()` to
include the new slots before stepping again.

Round completion is processed by `pending()`. Drain results immediately after
that call, before assigning the new batch's decisions to trajectories:

```python
b = env.pending()
for result in env.drain_finished_rounds():
    key = (result.env_id, result.match_id, result.round_index)
    # Label all stored decisions for key with result.seat_return[acting_seat].
```

`RoundResult` exposes `env_id`, `match_id`, `round_index`, `order`,
`num_finished_seats`, `winning_team`, `gain`, `levels`, `fails`, `next_owner`,
`match_winner`, `round_level`, and `seat_return`. A standalone `Engine.end_round`
result has `env_id=-1`. `round_index` is zero based within a match and uses
32-bit storage, so matches longer than 127 rounds do not wrap. `match_id` is a
per-environment generation starting at zero and increments on automatic match
restart. Both identifiers reset on `reset()`; forks inherit the source match
identifier and use their new environment id.

`log_public_actions=True` records public events; the history trainer and the
history evaluators need it. Set `log_env_limit=4`
to record only environment ids 0 through 3; `-1` records all ids. Logging
preserves the same decisions and outcomes and includes automatically skipped
passes. Drain frequently to bound memory. Events are ordered within each
environment and contain:

| Field | Meaning |
|---|---|
| `env_id`, `match_id`, `round_index` | Source trajectory |
| `seat`, `phase` | Actor and phase before the action |
| `step` | Zero-based play step before the action; tribute actions do not increment it |
| `action` | Public concrete `Action`, including exact cards |
| `encoded_action` | Owned float32 `[ACT_DIM]` array; private tribute flags `[146:]` are always zero |
| `cards_left` | Actor's public remaining card count after the action |
| `forced` | True for an automatically skipped pass |

### Batched public history

`env.drain_public_batch()` consumes the same queue as `drain_public_actions()`;
use one of the two APIs for each drain. It returns a dictionary of owned,
C-contiguous NumPy arrays. Later environment operations, another drain, or
deleting the environment do not change the returned arrays.

| Key | Shape / dtype | Meaning |
|---|---|---|
| `env_id`, `match_id`, `round_index` | `[N]`, int64 | Source trajectory, in scalar event order |
| `phase` | `[N]`, int64 | Phase before the action |
| `tokens` | `[N, 186]`, uint8 | The same bytes as `train.logs.public_token(event)` |

The token contains four seat bits, 154 action features and 28 cards-left bits.
Private tribute flags (token columns 150 through 157) are zeroed while copying;
no forced-pass flag, observation, legal candidate set or hidden hand is read
into this batch. Forced and voluntary passes have the same public encoding.
Empty drains retain these shapes with `N = 0`; logging and `log_env_limit`
have the same behavior as the scalar API.

`env.drain_public_arrays()` drains the queue as
`(env_id, seat, phase, round_index, cards_left, forced, encoded_action)`: six
int32 `[N]` arrays and one float32 `[N, ACT_DIM]` with the private tribute flags
zeroed. `forced` is engine metadata and must not reach an actor.

`MatchEventStore.ingest_batch()` validates one complete batch and appends
contiguous runs to their match streams, retaining each match's event order.
`PublicStream.extend_tokens(tokens, rounds, phases)` provides the corresponding
validated append for a single stream. Both copy their input, and old read-only
stream views remain unchanged after append, capacity growth and reset.
`HistoryCollector` uses the batched drain for the standard `MatchEventStore`.
Specialized stores, including `RoundEventStore`, keep their scalar `ingest`
override; environments without the new method also keep the scalar path.

## Round-log schema 2

`train/logs.save_round` writes schema 1 when called without `meta`. Its only
caller outside the tests is the legacy MLP trainer (`train/dmc.py`, into the
run's `belief/` directory); the history trainer writes no round logs. Passing
`meta` gives schema 2, which adds styled-opponent labels. Nothing outside the
tests passes `meta` today; archived datasets from the belief experiments use it.

| Field | Shape / type | Meaning |
|---|---|---|
| `schema_version` | scalar int | `2` |
| `group`, `obs`, `hidden`, `seat`, `prefix`, `tokens` | as schema 1 | Unchanged |
| `match_id` | scalar int64 | Source match, per environment |
| `round_index` | scalar int64 | Zero-based round within that match |
| `env_id` | scalar int64 | Source environment |
| `driver` | int64 `[decisions]` | `0` policy-driven, `1` bot-driven, per decision |
| `seat_driver` | int64 `[4]` | Driver of each of the four seats for this match |
| `styles` | float32 `[4, STYLE_DIM]` | Style vector of each seat; NaN when unknown |
| `style_region` | str | `train`, `heldout`, `mixed` or `unknown` |
| `styled` | bool | Whether the collection requested styled opponents |

`driver` is derived from `seat_driver[seat]`, so a policy row can never be
marked bot-driven and a bot row can never be marked policy-driven. The reader
`train/belief_probe.load_rounds` needs only the belief tensors and accepts schema
1, 2 and 3.

## Round-log schema 3

Passing `token_metas` (with `meta`) to `save_round` gives schema 3 on top of
schema 2. It records the candidate set each policy seat chose from and per-token
metadata, for an offline behaviour probe. The collector and the probe were
removed on November 29, 2026 ([record](reports/code-cleanup-2026-11-29.md)); the
writer stays, but nothing calls it with `token_metas` now. Every candidate carries its abstract id
(`Action.abstract_id`, one of `gd.NUM_ABSTRACT` = 393 play entries).

| Field | Shape / type | Meaning |
|---|---|---|
| `schema_version` | scalar int | `3` |
| `cand` | uint8 `[sum_k, ACT_DIM]` | Ragged candidate rows of all decisions, in order |
| `cand_offsets` | int64 `[decisions + 1]` | Row range of each decision inside `cand` |
| `cand_abstract` | int64 `[sum_k]` | Abstract id of each candidate |
| `choice` | int64 `[decisions]` | Index of the chosen candidate; `cand[offset + choice]` equals the token at `prefix` |
| `token_abstract` | int64 `[tokens]` | Abstract id of each public token, `-1` for tribute exchanges |
| `token_forced` | int64 `[tokens]` | `1` for an automatically applied pass |
| `token_phase` | int64 `[tokens]` | Engine phase of the token's action |

The removed probe joined the rounds of one `(env_id, match_id)` in `round_index`
order, so a decision's `prefix` became an offset into the whole match, and
rejected a match whose earlier rounds were missing. A dataset read again needs
the same treatment.

## Notes on the event stream

Tribute payments are settled together after all payers choose, so the first
payer's `cards_left` can still be 27 at its selection event. The play-phase
stream is the complete ordered play/pass history. It contains no hidden hands;
`hidden_counts` must be stored separately as labels. `reset()` clears undrained results and events.
