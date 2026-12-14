[中文](recent-training-runs-2026-12-04.md) | **English**

# Review of recent training runs (2026-12-04)

u25792 of the November 30 line is the best checkpoint so far against DanLM. It learns more slowly than early on, but the most recent 366 million decisions of extra training still paid off. The other line of December 4, which gives the model public card statistics directly, shows no strength advantage yet over its first 406 million decisions. Recommendation: let the main line run as planned to u36000, then re-test with 20,000 deals.

![Left: the main line's whole-run net level difference against DanLM. Right: a zoom on measured checkpoints from the early training of the four lines](assets/recent-training-runs-2026-12-04.png)

## Where the main line wins

In 20,000 duplicate deals (40,000 rounds), u25792 nets +0.093 levels per deal against DanLM [0.078, 0.110], with win rate 50.98% [50.59%, 51.34%]. Removing the first 4,000 deals that were reused many times before, the remaining 16,000 deals still give +0.092 levels [0.074, 0.110] and win rate 51.04% [50.62%, 51.46%]. All single-round, both sides picking the highest-scoring move, no search. [u25792 evaluation and raw data](greedy-fresh-u25792-2026-12-04.en.md)

In the 8,000 rounds played by both u20212 and u25792, our side's double-down went from 1,846 to 1,967 rounds, and the opponent's double-down went from 1,854 to 1,684. A double-down means two teammates take the first two places, and the team levels up three. Together these two items contribute +0.109 levels/round; the 1st/2nd-level win-loss changes together offset about 0.032 levels/round. The total net level difference of the two versions therefore rose by 0.077 [0.033, 0.121], while the single-round win rate rose only 0.36 percentage points [−0.69, +1.41]. This breakdown reflects final placings and cannot yet locate which move produced the gain.

### How much more each extra 100 million decisions wins

The table below subtracts per deal over the same 4,000 deals, then divides by the number of decisions added in the interval. 100 million decisions means the model plays or passes 100 million times at the table.

| Training interval | Cumulative decisions (100 million) | Net level difference per round gained per extra 100 million decisions (95% interval) |
|---|---:|---:|
| u2232 → u5332 | 1.46 → 3.49 | +0.151 [0.128, 0.175] |
| u5332 → u8809 | 3.49 → 5.77 | +0.057 [0.035, 0.077] |
| u8809 → u16740 | 5.77 → 10.97 | +0.031 [0.023, 0.041] |
| u16740 → u20212 | 10.97 → 13.25 | +0.033 [0.012, 0.053] |
| u20212 → u25792 | 13.25 → 16.90 | +0.021 [0.009, 0.034] |

The difference in rate between the last interval and the earliest is −0.130 [−0.157, −0.103], and against the immediately preceding interval it is −0.012 [−0.040, +0.017]. The slowdown from early training to now is real; the last two intervals cannot be told apart. From u8809 to u25792 together, each 100 million decisions adds 0.028 levels [0.024, 0.033]. [Per-deal recomputed results](data/recent-training-runs-2026-12-04/comparison.json)

## Two same-training-amount comparisons with public card statistics exposed

The December 4 line gives the model public summaries directly, such as "which cards each player has played in this deal", while the November 30 line has to read them from the play history itself. Both runs were trained from scratch with the same training seed. The December 4 line also changed GPUs and the way gradients are summed. The table below uses the same number of updates, the same 4,000 standard deals and the same DanLM opponent, scoring all rounds.

| Checkpoint | Cumulative decisions | Nov 30 line net level difference per round | Dec 4 line net level difference per round | Dec 4 line minus Nov 30 line (95% interval) |
|---|---|---:|---:|---:|
| u4588 | 301 million | −0.411 | −0.436 | −0.025 [−0.071, +0.022] |
| u6200 | 406 million | −0.314 | −0.325 | −0.012 [−0.058, +0.034] |

From u4588 to u6200 the December 4 line itself improves by 0.111 levels [0.063, 0.156]. Over the same period, the gap between the two lines' improvements is +0.014 [−0.052, +0.078]. The two existing points do not show which line learns faster per 100 million decisions. Each of the two runs has only one training instance, and the intervals reflect card-draw error only.

Run times differ a lot. Taking the same window u4389 to u4588 and computing from the cumulative training time in the logs, the December 4 line takes 4.89 seconds per update and the November 30 line 9.68 seconds. The former uses two RTX PRO 6000 and adds gradients on the GPU; the latter uses two L40S and the original synchronization. A test on identical machines that changed only the gradient-adding method measured 6.15 → 4.76 seconds. [Same-machine speed test](speed-hf-rtx6000-2026-12-04.en.md)

## What the earlier rounds each showed

- **Old main line and the widened version.** Trained for the same 2.332 billion decisions, the widened version beats the old main line against DanLM by 0.391 levels per round [0.370, 0.413]; with a rough conversion to equal GPU time it is still 0.239 levels higher [0.217, 0.261]. The old main line was later trained to 12.81 billion decisions, where u195450 scores −0.131. The November 30 line at u16740 (1.097 billion decisions) can already beat it directly, with +0.145 levels per round [0.109, 0.181] over 4,000 duplicate deals without tribute, the old main line choosing moves as it did in its own training. [Widened-version comparison](large-vs-old-2332M-2026-11-27.en.md) · [Old vs. new head to head](h2h-u16740-u195450-2026-12-03.en.md)
- **November 27 new recipe.** At about 300 million decisions, on the same 384 deals as the old main line, it leads by a net 1.50 levels [1.34, 1.66]. This round also let the scoring network directly see which cards remain after each way of playing, see the other playable options, and fixed a problem of many units not responding. The early progress can be attributed to the whole set of changes; the individual contributions were not separated. [Same-training-amount comparison](main-new-efficiency-2026-11-29.en.md) · [Changes and measurements](from-scratch-run-2026-11-27.en.md)
- **November 29 short run.** Stopped at u2334. The later-measured u2232 reaches −0.614 levels [−0.651, −0.577]. The November 30 line at the same training amount is −0.655, and the difference between the two (Nov 30 minus Nov 29) is −0.041 [−0.089, +0.005]. This point is not enough to judge whether changing the old checkpoint's seats to always play the highest-scoring move improves strength. November 29 changed the playable options, so curves that cross that day serve only as historical reference. [Short-run per-deal records](data/recent-training-runs-2026-12-04/nov29-u2232.json.gz) · [Nov 30 u2232](data/greedy-fresh-u8809-2026-12-02/danlm-u2232-4000.json.gz)

## Re-check data

This time u6200 of the November 30 line was additionally evaluated on the Mac, using the standard evaluation script, seed 2026111001 and tribute fraction parameter 0.5, with the same evaluation source code and deal set as u6200 of the December 4 line. The raw results keep the fingerprints of model, source and deal set. Learning rate, interval differences and the win-loss breakdown are all aligned on the same deals. 95% intervals come from resampling whole deals, 5,000 draws for each new comparison. The raw training logs of each run are on this machine at `.work/velocity-greedy-fresh-2026-11-30/eval/` and `.work/unmasked-run-2026-12-04/chk/run/`.

- [Nov 30 line u4588](data/greedy-fresh-u8809-2026-12-02/danlm-u4588-4000.json.gz) · [u6200 evaluated this time](data/recent-training-runs-2026-12-04/main-u6200.json.gz)
- [Dec 4 line u4588](data/recent-training-runs-2026-12-04/unmasked-u4588.json.gz) · [Dec 4 line u6200](data/recent-training-runs-2026-12-04/unmasked-u6200.json.gz)
- [Paired differences, learning rates, double-down counts and training timings](data/recent-training-runs-2026-12-04/comparison.json)
