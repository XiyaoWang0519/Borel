# Python API of the `gd` package

The pybind11 module is `gd._gd_core`; `python/gd/__init__.py` re-exports it.
The suites in `tests/` are the specification: whatever makes them pass is right.
Checked against the built module on November 29, 2026; the removals of
December 9, 2026 are noted where they happened.

## Oracle-shaped free functions

These mirror `oracle/gd_reference.py` exactly in argument and return shape so
that the cross-check tests can compare with `==`. Types are the oracle's
strings: `Single Pair Triple FullHouse Straight Tube Plate Bomb StraightFlush
JokerBomb Pass`. A key is an `int`, except for `Bomb` where it is the tuple
`(size, power)`.

```python
gd.card_id("HT") -> int                      # -1 when unparsable
gd.card_str(32) -> "ST"
gd.cards("S3 D3 H7") -> list[int]
gd.power(rank: int, level: int) -> int
gd.interpret(cards: Sequence[int], level: int) -> set[tuple[str, int | tuple]]
gd.best_readings(cards: Sequence[int], level: int) -> set[tuple[str, int | tuple]]
gd.beats(cand: tuple[str, key], top: tuple[str, key] | None) -> bool
gd.legal_actions(hand: Sequence[int], level: int,
                 top: tuple[str, key] | None) -> set[tuple[str, key, tuple[int, ...]]]
gd.abstract_id(action, level=None) -> int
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

Card IDs are 0 to 53 and levels are 0 to 12. `card_id` returns -1 for an
invalid token and `cards` skips invalid space-separated tokens. `card_str`
raises `ValueError` for an out-of-range ID. The round helpers require a full
permutation of seats 0 to 3, two team levels and two failure counts (0 to
127). Use `None` or -1 for an unset owner.

Pass a `gd.Action` to `abstract_id` whenever available. A full-house tuple
needs all five cards and the round level, as in
`gd.abstract_id(action.as_tuple(), level=12)`. The key alone omits the
pair's power. A straight-flush tuple likewise needs the cards for its suit.
Insufficient information raises `ValueError` instead of returning another
action's ID.

`legal_actions`, `is_legal`, `tribute_choices` and `back_tribute_choices` always
use the `house` rules; `legal_actions` uses the default `ActionConfig()`. Its
former `canonical` argument selected a configuration equal to the default and
was removed on December 9, 2026.

## Object API used by training

```python
gd.RuleConfig()          # same as .house(); also .ogd() and .botzone()
gd.WildUsage             # .Minimal, .All
gd.TributeTie            # .Upstream, .LastFinisher, .Downstream
gd.Phase                 # Deal 0, Tribute 1, BackTribute 2, Play 3, RoundEnd 4, MatchEnd 5
gd.ActionConfig()        # .prune_dominated_readings (default False), .suit_dedup (default False), .wild_usage (default All); .full() classmethod, equal to the default
gd.Action                # .type (str) .key .bomb_size .wilds .fh_pair_rank .cards (list[int]) .abstract_id .is_pass .as_tuple()
gd.DealSpec              # .hands (4 lists) .level .team_levels .fails .owner .leader .prev_order
gd.MatchState            # see the table below
gd.Engine(rules=gd.RuleConfig.house(), actions=gd.ActionConfig())
gd.VecEnv(num_envs, num_threads=1, seed=0, rules=gd.RuleConfig.house(),
          actions=gd.ActionConfig(), encode=True,
          log_public_actions=False, log_env_limit=-1)
```

The `RuleConfig` fields Python can read and write are `tribute_tie`,
`tribute_between_partners`, `back_tribute_level_cards`, `back_tribute_fallback`,
`full_house_joker_pair`, `pure_wild_declarations`, `a_fail_on_loss`,
`a_fail_limit`, `a_fail_reset_level`, `first_leader` and `fixed_first_leader`.
`first_leader` takes `gd.FirstLeader.Random` (the default, RULES O6) or
`gd.FirstLeader.Fixed`, which makes seat `fixed_first_leader` lead round 1 of
`new_match`; it is meant for tests and replays. The unread
`pass_a_requires_owner` and `shuffle_limit` were removed on December 9, 2026
(owner decision, 2026-11-29). The other fields of `cpp/include/gd/config.h` are reachable only through the three
profile constructors. Values per profile and the `DealSpec` defaults are in
[STATE_SPEC.md](STATE_SPEC.md); what the wild-card and tribute fields do to the
candidate list is in [MOVEGEN_SPEC.md](MOVEGEN_SPEC.md).

| `MatchState` | What |
|---|---|
| `levels`, `fails`, `owner`, `round_index`, `winner` | Match bookkeeping; -1 means none |
| `phase`, `level`, `to_move`, `order` | Round phase, round level, seat to act, seats by finish position (-1 padded) |
| `top_is_open` | True when the seat to move leads |
| `at_deal_start` | True after dealing, before any tribute choice or play. Includes anti-tribute. The first, still private choice of a double tribute ends this state. |
| `hand_size(seat)` | Number of cards held, including duplicates. Use this for public counts without copying card ids. |
| `hand(seat)`, `played(seat)` | Card ids in hand (private) and already played (public) |
| `observation(seat, rules=house)` | float32 `[OBS_DIM]`; pass the rules the match uses |
| `hash()` | Platform-independent state hash ([coverage](STATE_SPEC.md#hashing-and-serialization)) |
| `serialize()`, `MatchState.deserialize(blob)` | Native layout with zeroed padding on write. Only the length is checked on read ([contract](STATE_SPEC.md#hashing-and-serialization)) |
| `determinize_uniform(observer, seed)` | Copy with the unseen cards reshuffled among the other seats, consistent with public information |
| `determinize_weighted(observer, seed, weights, *, conditional=False)` | The same with 162 weights, `weights[(r - 1) * 54 + card]` for the seat `r` places after the observer |

Both samplers run in the play phase. They reserve publicly known copies
and respect the maximum power a payer could have kept, excluding wilds.
Paying a red joker rules out keeping another. An anti-tribute fixes both
red jokers until played. The uniform sampler gives equal probability to
each compatible permutation of the remaining copies. By default, the weighted sampler
deals restricted copies first, weighting a seat by its compatible placements
times its card weight, then draws by card weight among seats with room.
If all feasible seats have zero weight for the current copy, this mode
falls back to the unweighted draw for that copy.

With `conditional=True`, each legal assignment of **remaining physical
copies** has mass proportional to the product of the selected seat weights.
Known holdings are fixed first. The sampler sums over all compatible ways
to fill the remaining seats. A zero total mass raises `ValueError`.
Both modes require 162 finite nonnegative weights. The public constraints
describe the built-in rule profiles. A `MatchState` does not store custom
rule overrides.

| `Engine` | What |
|---|---|
| `new_match(state, seed)` | Start a match in place |
| `set_deal(state, deal)` | Start from a `DealSpec` |
| `begin_round(state)` | Deal and open the next round, tribute included |
| `legal_actions(state)` | `list[Action]` for the seat to move, in any phase |
| `apply(state, action)` | Apply one action and resolve forced passes |
| `end_round(state)` | Close the round, update the match, return a `RoundResult` |
| `auto_pass` | Read/write; False asks seats whose only play is pass |
| `encode_action(action, state, seat)` | float32 `[ACT_DIM]` |
| `encode_actions(actions, state, seat)` | Contiguous float32 `[len(actions), ACT_DIM]`. Encodes the supplied sequence in order, including repeated actions. The empty sequence gives `[0, ACT_DIM]`. |
| `greedy(state, seed=0)` | Candidate index chosen by the greedy player, tribute heuristic included |

| Module constants | What |
|---|---|
| `OBS_DIM` 1849, `ACT_DIM` 154, `NUM_ABSTRACT` 393 | Sizes |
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
b.match_id   -> np.ndarray [B] int64
b.hidden_counts -> np.ndarray [B, 3, 54] uint8
env.step(choices)             # np.ndarray [B] int32, one index per pending row
env.drain_finished_rounds()   # list[RoundResult]
env.drain_public_actions()    # list[PublicActionEvent], only when logging enabled
env.drain_public_batch()      # owned public-token arrays, same event queue
env.row_actions(row)          # list[Action] of a pending row, after pending()
env.num_envs
```

`match_seeds` takes one seed per slot and excludes `deals`. The slot count is
fixed at construction. The search-branch API (`fork`, `load`, `idle_count`,
`stop_at_round_end`) and `drain_public_arrays` had no caller and were removed
on December 9, 2026, together with the hand-written styled bot (`StyleParams`,
`Engine.styled`, `set_styles`, `styled_choice`, the `STYLE_*` constants).

`hidden_counts` contains the actual remaining hand counts of relative seats
`+1` (LHO), `+2` (partner), and `+3` (RHO), in card-id order. These are
**privileged training targets**, never policy inputs. `obs` remains limited to
the acting player's hand and public information. `greedy_choice` is a local
candidate index from the in-engine greedy player, including the tribute
heuristic. Reading it does not advance any environment RNG.

The observation's known-holdings block has one bit per card and other seat for
cards publicly known to be in that hand: tribute and back-tribute transfers and
the red jokers shown at an anti-tribute, minus what was played since. The rule is
in [STATE_SPEC.md](STATE_SPEC.md#publicly-known-holdings). Its corrections kept
the layout and dimensions: archived checkpoints load unchanged, but their inputs
can differ in tribute and anti-tribute rounds from the ones they were trained on.

All `DecisionBatch` arrays are read-only views backed by ordinary CPU memory.
The batch keeps its environment alive, but its views must be copied before the next
`pending()`, `step()` or `reset()`. This memory is **not CUDA-pinned**;
CUDA learners explicitly copy into pinned staging tensors when using
asynchronous transfers. With `encode=False`, `obs` and `cand` have shapes
`[0, OBS_DIM]` and `[0, ACT_DIM]`; metadata and private labels are still present.

Call `reset()` before `pending()`, and call `pending()` before each `step()`.
Choices must be a contiguous, one-dimensional NumPy `int32` array of exactly
`B` valid local candidate indices. Invalid input raises an exception before
any environment advances. Reusing a consumed batch, malformed deal fields,
and invalid environment/row indices are rejected.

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
restart. Both identifiers reset on `reset()`.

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
| `tokens` | `[N, 186]`, uint8 | The same bytes as `train.public_history.public_token(event)` |

The token contains four seat bits, 154 action features and 28 cards-left bits.
Private tribute flags (token columns 150 through 157) are zeroed while copying;
no forced-pass flag, observation, legal candidate set or hidden hand is read
into this batch. Forced and voluntary passes have the same public encoding.
Empty drains retain these shapes with `N = 0`; logging and `log_env_limit`
have the same behavior as the scalar API.

`MatchEventStore.ingest_batch()` validates one complete batch and appends
contiguous runs to their match streams, retaining each match's event order.
`PublicStream.extend_tokens(tokens, rounds, phases)` provides the corresponding
validated append for a single stream. Both copy their input, and old read-only
stream views remain unchanged after append, capacity growth and reset.
`HistoryCollector` uses the batched drain for the standard `MatchEventStore`.
A `MatchEventStore` subclass that overrides `ingest` keeps its scalar
override; environments without the new method also keep the scalar path.

## Round logs (removed)

`train/logs.py` wrote per-round training logs for the MLP-era belief and behaviour
probes (schema 1; schema 2 added styled-opponent labels; schema 3 added candidate
sets and per-token metadata). Nothing had called it since the legacy MLP trainer was
removed, and it was deleted on December 9, 2026 together with `train/belief_probe.py`.
Archived datasets keep their format; commit `d18381a` has the writer, the reader and
the field tables.

## Notes on the event stream

Tribute payments are settled together after all payers choose, so the first
payer's `cards_left` can still be 27 at its selection event. The play-phase
stream is the complete ordered play/pass history. It contains no hidden hands;
`hidden_counts` must be stored separately as labels. `reset()` clears undrained results and events.
