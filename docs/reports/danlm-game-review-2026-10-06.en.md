[中文](danlm-game-review-2026-10-06.md) | **English**

# Game review against DanLM: what the main line learned and what it still lacks (2026-10-06)

Question: look at the games themselves, not just the statistics. What did the main line learn from early on to m3? Where does it still fall short of DanLM?

## Setup

- 4 main-line checkpoints: u675 (44M decisions), u9989 (655M), u20264 (1.33B), m3 u43276 (2.84B).
  Each played DanLM on the first 300 deals of the official DanLM evaluation set (seed 20260929, tribute ratio 0.5), duplicate-style with two games per deal,
  using the evaluation default policy (greedy). The four checkpoints total 2,400 games, with every step recorded (hand, remaining card counts,
  the model's probabilities for its top 4 candidates).
- Scores agree with the official 4,000-deal numbers: u675 −2.13, u9989 −1.72, u20264 −1.38, m3 −0.61 levels per game
  (official: u9989 −1.73, u20264 −1.36, m3 −0.665).
- 21 deals were rendered as Chinese game records and handed to 7 Sonnet subagents for hand-by-hand review:
  - Progress group, 9 deals: u675 lost ≤−2 and m3 won ≥+1, same deal compared.
  - Weakness group, 9 deals: m3 lost both games, averaging ≤−2. In duplicate play DanLM won with the same cards, so we compare how each side played the same hand.
  - Recent group, 3 deals: u20264 lost both games and m3 won both.
- I spot-checked the subagents' key conclusions against the game records (deal-104, 68, 268, 111, 73, 10); below I write only what was verified or can be matched up.
- Code and data: `.work/danlm-games-2026-10-06/`. `record.py` records games, `render.py` renders them, `select.py` selects deals,
  `bombstats.py` counts bombs; `review/*.txt` are the game records the subagents read.

## What it learned (u675 → m3)

1. Saving bombs for the critical moment:
   - deal-68: u675 played a straight flush and four bombs within its first 28 plays. With the same cards, m3 used a six-9 bomb to win back the lead only when an opponent was down to 3 cards,
     then used 8888 when it had 5 cards left, leaving ♥A as the last play to go out.
   - deal-104: u675 used a straight flush to beat East's 222 full house, when 2 is the smallest card at rank K.
2. Not breaking up whole blocks: it opens with small combinations or singletons, preserving plates, straights and bombs (deal-104, 161, 64, 268).
3. Sending the partner out: after bombing to win the lead, it leads a small card so a partner with one card left can go out (deal-104 #55→#59→#61, deal-161 #92→#94).
4. Blocking the opponent's last play: it bombs to win the lead as soon as an opponent drops to 1 card (deal-268 #57→#59).
5. It also judges who should bomb (newly learned from u20264 → m3): deal-111 #10 is the identical position.
   u20264 South (27 cards) answers West's bomb with a straight flush at probability 0.99; m3 South passes at probability 0.92,
   letting North, who has only 16 cards, answer with a smaller Q bomb.

Statistics over all 300 deals point the same way ("early bomb" = a bomb played while the player holds ≥20 cards and the opponents' minimum is ≥15 cards):

| Side playing the bombs | Bombs per seat per game | Early-bomb share | Share of bombs played when an opponent has ≤5 cards | Share of games finished with a bomb |
|---|---|---|---|---|
| u675 | 1.30 | 47% | 7% | 0.3% |
| u9989 | 1.34 | 36% | 20% | 1.0% |
| u20264 | 1.39 | 34% | 23% | 2.3% |
| m3 u43276 | 1.47 | 23% | 32% | 6.0% |
| DanLM (in the games against m3) | 1.63 | 23% | 29% | 9.6% |

## What it still lacks (weakness group)

1. Combination structure (medium-to-high confidence):
   - deal-31 a: South breaks the two straights 3–7 and 10–A into singletons, and also uses a 6 bomb on the small joker while holding 26 cards.
   - deal-294 a: South breaks five Aces into a full house and a pair.
   - deal-73 a: North breaks four 10s to build a straight flush; DanLM, with the same hand, goes out using a 10 bomb.
   The statistics support this: in duplicate play both sides hold the same cards, yet m3 plays 1.47 bombs per game against DanLM's 1.63.
   This means the model forms fewer bombs, or its bombs get broken up.
2. Early bombing appears only in a few deals (deal-73 a plays 7 bombs at 27 cards). Across all 300 deals, m3's early-bomb share (23%)
   already equals DanLM's. So early bombing is no longer a general problem; the main gap is in combination building.
3. Endgame planning: the share of games finished with a bomb is 6% for m3 and 10% for DanLM.
   deal-185 a #29: North has 6 cards left and leads three 2s instead of the 222+88 full house, leaving three scattered cards and never regaining the lead.
   deal-218 a: the opponents have 2–4 cards left, all singles, yet the model keeps leading singles.
4. Tribute / return tribute (medium confidence): in deal-10 DanLM returns ♠4 to its partner to complete a bomb; in deal-185 our side returns a 2 to the opponent.
   Note that this is not something the model learned: for these checkpoints, tribute and return tribute are chosen by a fixed rule (`tribute_policy` defaults to heuristic),
   so this item is a problem with the rule.

## Limitations

- The 21 deals are deliberately chosen extreme cases, used to find concrete examples, not representative of the average. For quantitative conclusions rely on the 300-deal statistics.
- The subagent reviews contain misreadings. Example: for deal-268 the subagent wrote "South has only 1 card left yet leads a consecutive-pairs tube"; in fact South led the tube from 7 cards and was left with 1.
  Every conclusion in this report was spot-checked against the game records.
- The opponents' plays change with ours, so single-step attribution is uncertain.
