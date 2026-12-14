[中文](rules-web-check.md) | **English**

# Rules Web Check Report (RULES.md vs Public Authoritative Sources)

Date: 2026-09-22. Read-only check, no code changed. The subject is the house decisions in sections 3 to 9 and section 13 of `docs/RULES.md` v0.2.

## Sources and reliability

| Code | Source | Reliability |
|---|---|---|
| S1 | The full text of the General Administration of Sport's Chess and Card Sports Management Center, "Competitive Guandan Competition Rules (Trial)", reprinted: https://www.sohu.com/a/621481154_121124679 (see also https://www.guanjunzhilu.com/index.php/2024/07/25/guandanbisaiguize/ , https://www.52hrtt.com/ny/n/w/info/F1702965842341 ) | Highest. The original on the official website could not be fetched directly; a full-text media reprint was used, and several reprints agree. That reprint omits item 8 of article 3 (the definition of a bomb); the comparison rules for bombs are in article 4. |
| S2 | Chinese Wikipedia "Guandan": https://zh.wikipedia.org/zh-hans/掼蛋 (citing the 2017 Jiangsu simplified rules, etc.) | Medium. Used to summarize regional variants. |
| S3 | NetEase article "Basic Guandan rules and examples of professional competition rules": https://www.163.com/dy/article/KI4HEOK50511CTRH.html | Medium-low. Secondhand material. |
| S4 | Discussions of "playing A three times" on Tongcheng You, Zhihu and Baidu Zhidao: https://www.tcy365.com/news/d27855.html , https://www.zhihu.com/question/642304224 | Low to medium; represents platform and casual-game practice. |
| S5 | DanZero arXiv 2210.17087 (HTML v1) | Medium. Covers only the main points of the rules. |
| S6 | OpenGuanDan arXiv 2602.00676 (HTML) | Medium. The repository's alignment baseline. |

The official rule pages of JJ, QQ Games and Tencent could not be fetched: the pages refused connection, or the search results had only third-party paraphrases. The original of the 2017 Jiangsu simplified rules exists only as a news page, with no attachment.

## Summary table of the check

| Rule item | Repository practice | What authoritative sources say | Conclusion | Source |
|---|---|---|---|---|
| Cards and ordering | 108 cards; big joker > small joker > level card > A > … > 2 | S1 article 4: the same rank order | Consistent | S1 |
| Level card | The 8 cards matching this deal's level | S1 article 2 item 14: cards whose rank equals the number of levels the previous deal's 1st finisher gained, "8 in total" | Consistent | S1 |
| Wild card | The heart level card can substitute for any card from 2 to A, not for jokers; played as a single it is just the level card | S1: "the heart level card can substitute for any card (excluding the big and small jokers)" | Consistent | S1, S2, S5, S6 |
| Level card inside a straight and so on | Positioned by natural rank | S1 article 5: in straights, consecutive pairs and consecutive triples it "can only be inserted by its rank" | Consistent | S1 |
| Pair | Includes a pair of big jokers and a pair of small jokers; big joker plus small joker is not a pair | S1 article 3: pairs "include two big jokers and two small jokers" | Consistent | S1, S2 |
| Full house with a joker pair (O3) | Allowed | S1 defines a full house as a triple plus a pair, and since a pair includes a joker pair, it is allowed; only the triple's size is compared | Consistent with the official rules; some folk rules do not allow a joker pair | S1; both views appear on Baidu Q&A |
| Straight | Exactly 5 cards; A can count as 1 or as the card after K; no wraparound; no jokers | S1: five single cards of adjacent ranks; A "can be used as the lowest rank 1" in straights, consecutive pairs, consecutive triples and straight flushes | Consistent. The official text does not explicitly forbid wraparound, but that is the common understanding | S1, S2 |
| Consecutive pairs, plate | 6 cards each, A can be low | S1: consecutive pairs (3 pairs), consecutive triples (2 triples) | Consistent | S1 |
| Bomb | 4 to 10 cards, 9 and 10 cards need wild cards | S1: more cards is higher, equal counts compare rank. A platform note says 8 cards plus 2 wild cards equals 10 cards | Consistent | S1, S2, the platform note found by search |
| Straight flush | Higher than a 5-card bomb, lower than a 6-card bomb; suits are not compared | S1: "four jokers > bombs of more than five cards > straight flush > five-card bomb" | Consistent | S1, S5, S6 |
| Four-joker bomb | Highest | S1: four jokers is the highest | Consistent | S1 |
| Comparing different play types | Non-bomb types cannot beat one another | S1: the seven types are compared only within the same type | Consistent | S1 |
| End of a trick | All other players still in the hand pass | S1: "when three players in succession pass, the trick ends" | Consistent (counted by players still in once someone has gone out) | S1 |
| Taking over the lead after a player goes out | If nobody beats the last play of the player who went out, their partner leads | S1 article 9: "their partner takes over the right to lead the next trick" | Consistent. Early Huai'an rules gave it to the next player; Wikipedia records this, and it is now rare | S1, S2, S5 |
| End of a deal | Ends on a double-up, or when three players have gone out | S1 article 8 item 4 | Consistent | S1 |
| Level up | 3, 2, 1 levels, capped at A | S1 article 2 items 12, 13: "A level must be played" | Consistent | S1, S5, S6 |
| Tribute | Give the largest card in hand, heart level card excluded; the last finisher leads after tributing | S1 article 10 | Consistent | S1 |
| Tribute refusal | In a single-down case the last finisher holds two big jokers; in a double-down case the two together hold two big jokers (2+0 or 1+1); the 1st finisher leads | S1: "the last finisher or the double-down side ... draws two big jokers, then refuses tribute", and the 1st finisher leads the first trick | Consistent | S1, S2, S5, S6 |
| Double tribute | The larger tribute card goes to the 1st finisher, the smaller to the 2nd; return tribute matches; the player tributing to the 1st finisher leads | S1 article 10 clause 3: same rule | Consistent | S1 |
| Double tribute with equal rank (O1) | The player before the 1st finisher (B+3) gives to the 1st finisher and leads | S1: when ranks are equal, "tribute in clockwise order". S3: "tribute left, return right", with the 1st finisher's next player leading first | **Inconsistent**, see item 1 below | S1, S2, S3 |
| Return tribute (O2) | Natural rank 2 to 10, and not a level card; if there is no returnable card, return the smallest | S1: return a card of "rank not above 10", and the smallest card if the whole hand is above 10. In S1's rank order the level card is above A. S3: when playing 10, the return card is not above 9 | Consistent | S1, S3 |
| Tribute between partners (O10) | Tribute and return tribute as usual | S1 does not list this case as an exception; a platform note states that tribute still happens when the 1st finisher and last finisher are partners | Consistent | S1, platform note |
| Passing A condition | In a deal at level A where our side is the declaring side, our side takes 1st finisher and the partner is not the last finisher | S1: "passing A means that at level A one member of the side playing A is the 1st finisher and their partner is not the last finisher" | Consistent | S1, S5 |
| Level A failure reset (O4) | A level-A deal played by the declaring side that fails to pass counts 1 time, an ordinary lost deal counts too; after 3 times, return to level 2 | S1 has **no** such rule; A can be played until passed. "Three failures back to 2" is common in casual games and on platforms, but what counts as one failure differs from place to place | A common casual variant, not an official rule | S1, S2, S4, S6 |
| Announcing the card count (O7) | Announce when 10 or fewer cards remain, affecting only the interface display | S1 article 11: a card-count card must be put out when no more than 10 cards remain. Nanjing and elsewhere use 6 | Consistent with the official rules | S1, S2 |
| First deal's first lead | Decided uniformly at random by the seed | S1 article 7: cut and flip to decide who draws first, and whoever draws the flipped card leads; in effect random | Consistent in effect | S1 |

## Real differences (ordered by impact on actual play)

1. **O1: who tributes to the 1st finisher and who leads when the double-tribute ranks are equal.** The official S1 writes "if the ranks are equal, tribute in clockwise order". The game is played counterclockwise, so clockwise tribute means each player tributes to the player before them, which is "tribute left, return right". The result is that the 1st finisher's **next player** `(B+1)%4` tributes to the 1st finisher and leads, and the previous player `(B+3)%4` tributes to the 2nd finisher. S3's original says "the 1st finisher's next player plays first". The repository's `TributeTie::Upstream` is exactly the opposite. This changes the seat that leads the first trick and the player on whom the return card lands, but it happens only in double-down cases where the two tribute cards are equally large, for example both tributing a small joker. The effect on training as a whole is small. To align with the official rules, we suggest adding a `Downstream` value to `TributeTie`, and, per item 6 of CLAUDE.md, first adding the test vectors (T-TRB-05, T-FLOW-10). In addition, OGD's fixed-by-seat practice of "next player tributes to the 1st finisher" gives the same pairing as the official rules when there is a tie.
2. **O4: level A failure reset.** The official competition rules do not have this. It is a common casual and platform variant, and versions also differ on how to count "one failure": Wikipedia records it as counting only when three consecutive deals each get a 1st and last finisher on the same side; OpenGuanDan counts only a 1st-plus-last finish as a failure; some versions count any deal without a double-up as a failure; a Zhihu answer explains it as "three deals in which I should have played A". The repository also counts lost deals as failures, which is a stricter way of writing it, not rare, but also not an official rule. The effect is at the match level: it changes the risk and reward of the level-A stage, but does not affect play within a single deal.
3. **The "declaring side" requirement for passing A, and handling when both sides are at A (section 8, items 5 and 6).** S1 writes only "the side playing level A". "Winning a deal where our side is declaring while the opponents are also at A does not count as passing A" is not stated explicitly in the official text and cannot be verified. Reading it by the official wording "the side playing level A" is compatible with the repository's practice, but it is not clearly specified in the official original.

## Conclusions on the six house decisions

- O1: **opposite to the official rules**. Officially the 1st finisher's next player tributes to the 1st finisher and leads.
- O2: consistent with the official rules. The level card is above A in rank order and so does not count as "not above 10"; the fallback rule is also consistent with the official rules.
- O3: consistent with the official definition; a few folk variants do not allow a joker pair.
- O4: not in the official rules, a common casual variant; how a failure is counted varies by place.
- O7: consistent with the official rules; Nanjing and elsewhere use 6 cards.
- O10: consistent with the official rules, which set no exception.

## Could not be verified

- The exact wording of item 8 "bomb" of article 3 of the official original (the reprint lacks this item).
- The specific wording of failure counting for playing A and of double-tribute ties on the original rule pages of the mainstream platforms (Tencent, JJ, QQ Games).
- The text of the 2017 Jiangsu simplified rules and the Huai'an local rules.
- The question of ownership when both sides are at level A (section 8 item 6 of the repository).
