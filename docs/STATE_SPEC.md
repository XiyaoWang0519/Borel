# Round and match state machine: the implementation contract

Companion to `cpp/include/gd/state.h` and [RULES.md](RULES.md) sections 7, 8 and
9, which stay the acceptance standard. Checked against the code on
November 29, 2026. Tribute *candidates* are in
[MOVEGEN_SPEC.md](MOVEGEN_SPEC.md#tribute-candidates); the Python names are in
[PY_API.md](PY_API.md).

A rule profile is a set of `RuleConfig` values (`cpp/include/gd/config.h`):

| Field | `house` | `ogd` | `botzone` |
|---|---|---|---|
| `tribute_pairing` | Power | SeatGeometry | as house |
| `tribute_tie` | Downstream | LastFinisher | as house |
| `tribute_between_partners` | true | true | true |
| `single_tribute_partner_leads` | false | false | true |
| `allow_wild_level_tribute` | false | false | true |
| `back_tribute_max_rank` (rank index) | 8 (ten) | 8 | 7 (nine) |
| `back_tribute_level_cards` | false | false | false |
| `back_tribute_fallback` | true | false | false |
| `return_from_original_hand` | false | false | true |
| `pure_wild_declarations` | true | false | true |
| `full_house_joker_pair` | true | true | true |
| `a_fail_on_loss` | true | false | as house |
| `a_fail_limit` (0 = no reset) | 0 | 4 | as house |
| `a_fail_reset_level` (rank index, 0 = deuce) | 0 | 0 | as house |
| `double_win_tail` | NextFollower | AscendingSeat | as house |
| `first_leader` | Random | Random | Random |

Ownership is always required to pass A, and a match never ends by reset count;
neither has a field (the unread `pass_a_requires_owner` and `shuffle_limit` were
removed on 2026-12-09).

## Phases

`Deal -> Tribute -> BackTribute -> Play -> RoundEnd`, then either the next
round or `MatchEnd`. Round 1 of a match skips both tribute phases, and so does
an anti-tribute round.

A decision is needed in `Tribute`, `BackTribute` and `Play`. The engine
resolves forced moves itself: when a seat's only legal play is pass, it passes
and records it without the caller being asked. `legal_actions` therefore never
returns a single-element pass list during `Play`, unless the caller turned this
off with `Engine::set_auto_pass(false)` (trace replay needs to see those
decisions).

## Playing a trick (RULES.md 7.2)

`top` of type `Pass` means the trick is open and `to_move` must play.
Otherwise the seat may pass or beat `top`.

A play sets `top`, `holder` and resets `passes` to 0. A pass increments
`passes`. After a play that empties a hand, append the seat to `order`, set
`finish_pos`, and test the round-end conditions of 7.3 **before** advancing.

The trick ends when `passes` equals the number of active seats other than
`holder`, counting `holder` only if it is still active. Then:

1. `holder` still active: `holder` leads.
2. `holder` finished with that play: `partner(holder)` leads, the teammate
   lead. The partner is always active at that point.
3. Defensive fallback: the next active seat after `holder`.

Clear `top`, `holder` and `passes` at every trick start. `to_move` always
advances to the next **active** seat.

## End of a round (RULES.md 7.3)

The round ends as soon as both members of one team have finished, or three
players have finished. Seats that never ran out keep their cards; their
relative order in `order` follows `double_win_tail`:

* `NextFollower` (house): by seat, starting from `next(Follower)`.
* `AscendingSeat` (ogd): by ascending seat index.

No rule depends on it, but the two profiles must log it identically to their
references or the replay diff reports phantom divergences.

## Levels, ownership and level A (RULES.md 8)

`end_of_round` is normative and mirrors `gd_reference.end_of_round`, extended
by two config fields:

* `a_fail_on_loss` (house true, ogd false): whether a *lost* owned round at
  level A counts as a failure. Both profiles count an owned A round won with
  Banker and Dweller.
* `a_fail_limit` (house 0, ogd 4): the reset to `a_fail_reset_level` fires when
  the count reaches it. 0 disables the reset, which is the house rule since
  September 22, 2026 (RULES.md 8 item 7); the count then only saturates at 127.
  The simulator increments first and compares with `> 3`, which is why its
  effective limit is 4.

Order of operations, which the oracle pins: decide the match win, then count
the failure, then promote the round winner, then apply the reset.

`seat_return` is the per-round training return of DESIGN.md 8.2: `+3`, `+2` or `+1` for both
seats of the Banker's team by the partner's finishing position and the negative
for the other team, except that in a level-A round owned by the Banker's team
and won with Banker and Dweller every seat scores 0, because that result cannot
pass A. The four values always sum to zero.

## Tribute (RULES.md 9)

Let `B, F, T, D` be the previous round's finishing order.

**Single tribute.** If `D` holds both red jokers: anti-tribute, no cards move,
`B` leads. Otherwise `D` gives one card to `B`, `B` returns one to `D`, and `D`
leads, or `D`'s partner when `single_tribute_partner_leads` is set (Botzone).
This holds even when `D` is `B`'s partner; with `tribute_between_partners` off
that case moves no cards and `D` leads.

**Double tribute.** If the two losers hold both red jokers between them, in any
split: anti-tribute and `B` leads. Otherwise both losers choose a tribute card,
then both receivers return one.

Who receives which card depends on `tribute_pairing`:

* `Power` (house): the higher card goes to `B`, the other to `F`.
* `SeatGeometry` (ogd): the loser at `(B + 1) % 4` always pays `B` and the
  loser at `(B + 3) % 4` always pays `F`, whatever the cards are.

The payer of the higher card leads under both profiles. On a tie under
`Power` pairing, `tribute_tie` decides: `Downstream` (house, the official rule)
has the Banker's downstream seat `(B + 1) % 4` pay `B` and lead, `Upstream`
has the upstream seat `(B + 3) % 4` pay `B` and lead. Under `LastFinisher`
(ogd) the pairing follows `tribute_pairing` and the seat recorded last in the
previous finishing order leads.

Decision order inside the phase, so that the batch interface stays uniform:
both tribute decisions first, in payer order, then both back-tribute decisions
in receiver order. Tribute cards move together once all payers have chosen.
Returns also move together once all receivers have chosen. Pending choices
are hidden from the other participants. With `return_from_original_hand` a
receiver cannot return the card it just received. Record every movement in
`tribute_moves`, which is public and feeds the observation's tribute block and
the known holdings below.

Hands are back to 27 cards each when `Play` begins.

## Publicly known holdings

`RoundState::known_tribute_faces(seat)` gives the cards the other players are
certain that seat still holds. It feeds the observation's known-holdings block
(`kObsKnownHoldings`, 3 x 54) and the `suit_dedup` reduction. It has two sources:

* Tribute and back-tribute transfers, in order: receiving a card adds it, giving
  that face away removes it, even when the seat also holds an unseen copy.
* Anti-tribute: the seats holding the red jokers are public (RULES.md 10).
  `open_tribute` records them in `held_red_joker`. One holder has two, two
  holders have one each. Added to the observation on November 29, 2026; the
  layout did not change.

Cards that seat has played since are subtracted. The result is one bit per face,
set while at least one copy is still certain.

## DealSpec

`set_deal` accepts four hands, the round level, both team levels, the fail
counts and the owner. With `leader` set the round opens directly in `Play`.
With `prev_order` set it opens with the tribute phase (`Tribute`, or `Play` after
an anti-tribute), which is what tribute experiments and the duplicate-deal
evaluator need, and `round_index` is 1 instead of 0.

* Both set: accepted, `prev_order` wins and `leader` is ignored.
* Neither set: seat 0 leads. `set_deal` takes no seed and does not read
  `first_leader`.

`set_deal` starts `rng` from a fixed constant, so the rounds dealt after an
explicit deal are the same every time.

## Hashing and serialization

`hash` mixes fields one by one, so it does not depend on padding, pointer values
or the machine; RULES.md invariant 8 requires the same seed and action sequence
to hash identically everywhere. Covered: all four hands, the played sets, finish
positions and order, last actions (cards, type and key), round level, phase, seat
to move, top play, holder, passes, tribute state, first leader, and the match's
levels, fails, owner, round index, winner and previous order.

Not covered, and therefore not distinguished: `rng` (which decides later deals)
and `steps`. `held_red_joker` is not mixed either, but at an anti-tribute no card
has moved, so it follows from the hashed hands and played cards.

Python's `MatchState.serialize` preserves the native layout of the trivially
copyable state, including `rng` and `steps`. It writes zeros in alignment gaps
so replaying the same match on the same build yields the same bytes.
`MatchState.deserialize` accepts the previous padding values too. A subsequent
write normalizes the padding. The reader checks only length and has no version
tag. Use these blobs only with a compatible build and trusted inputs.
