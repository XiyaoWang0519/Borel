[中文](STATUS.md) | **English**

# How far GuanZero is from first place

**First reach the Botzone top five, then hold first place steadily, with a lead too large for short-term luck to explain.** Play is learned only from self-play starting from zero. External models and human games are used for evaluation only.

## Theorem u36456 has joined the Botzone ladder

On December 14 at 09:19 (Toronto), `Theorem_u36456` passed the [platform test](https://botzone.org.cn/match/6b1ff9f67645315f669a14ef) and entered at 1000 points. At 11:43 it was 81st on the [public ladder](https://botzone.org.cn/game/ranklist/65490c16ec1ab1389702dced) with 1016.24 points; fifth place had 1180.75. The first four pairs went 3 wins and 1 draw, from only two seats, so a stable rank cannot be read yet. [Replay of the two hands with the 8 of spades](topics/action-set-and-botzone.en.md#second-ladder-pair-the-spade-8-in-both-deals)

On December 14, one seat of the four-player table was swapped in turn among three candidates, partnered with Sketch, DanLM and guandan-rl. All three tables used the same 2,048 pairs of deals, two games per pair, with the seating reversed and the cards redealt for the second game. A pair won on the two games combined scores 1 point, a drawn pair half a point.

| Candidate | Points per 100 pairs | Gain over the old version [95% interval] |
|---|---:|---:|
| Old Theorem u21700 | 53.50 | — |
| Lemma u33232 | 54.07 | +0.57 [−0.50, +1.62] |
| Theorem u36456 | **55.36** | **+1.86 [+0.76, +2.99]** |

The [partner-swap results and the replay of two hands](reports/local-ladder-2026-12-14.en.md) support putting the new Theorem first. All three lineups include DanLM and do not cover the unpublished top ladder players. **This table cannot be converted into a rank.**

## Which decisions already have evidence

1. **Keep all single-precision values online.** The [platform test and the first four ladder pairs](topics/action-set-and-botzone.en.md#first-four-ladder-pairs) gave 202 responses, all reproduced. The platform's slowest was 2.301 seconds against a 6-second limit. Hands with very many possible plays still risk a timeout.
2. **Keep both training lines running in parallel.** Direct play [at the same number of decisions or similar training time](reports/local-ladder-2026-12-14.en.md#trained-to-the-same-stage-which-line-is-stronger) cannot tell which is stronger. The ceiling is still unanswered. Sketch finished training at u36000.
3. **No online search for now.** [Computing only when two players remain](reports/endgame-2026-12-14.en.md) gains Theorem at most 2.5 points on this batch of 6,144 pairs. [With guandan-rl searching](reports/local-ladder-2026-12-14.en.md#opponents-with-search-on), Theorem scores 8.01 fewer points per 100 pairs [5.69, 10.30]. The next step is to look at how to get the partner out earlier while three or four players still hold cards.
4. **Keep the per-round summary (每局摘要).** [Swapping in the previous round's partner record](reports/partner-history-2026-12-14.en.md) affects which cards are chosen, but using the real record was not measured to win more. The [blind-test table](reports/table-trial-2026-12-14.en.md) has passed simulation on this machine and in the cloud; the first public trial should be limited to 4 tables. It is not open yet, and the human sample is 0.

## Training and recovery

December 14, 11:52, Toronto time. Lemma has updated to u37864 and Theorem to u42435. The school compute has been renewed. The separate evaluation machine has been released. The current [credit guard](TRAINING.md#theorem-credit-and-recovery) was then expected to request a Theorem checkpoint and stop training at 18:56 on December 17, and to release the machine at 19:18. These times move as the balance refreshes; later plans are undecided.

Both lines continue from `training/2026-12-12-3b83aea95caf`; on recovery, avoid the withdrawn `9c77ebebf72c`. [Training and recovery](TRAINING.md) · [Progress against DanLM](reports/ladder-2026-12-13.en.md) · [Research boundary](DESIGN.md) · [Topics and reports](README.md) · [Glossary](GLOSSARY.en.md) · [Earlier status](archive/STATUS_HISTORY.en.md)
