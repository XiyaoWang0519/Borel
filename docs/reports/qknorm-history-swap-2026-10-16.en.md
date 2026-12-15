[中文](qknorm-history-swap-2026-10-16.md) | **English**

# Equal-length cross-deal public-history swap for two endpoints (2026-10-16)

Status: **All 707 same-position checks pass: both endpoints react only weakly to old history content, with just 2 first-choice changes each; this cannot be used to claim that opponent adaptation was learned or that the architecture fix succeeded.** The user authorized a same-position content-sensitivity check on the frozen endpoints;
no training, no weight updates, no change to the mainline, and no follow-up experiment launched.

## Question and scope

This follows the [FULL/ROUND match ablation](qknorm-diverse-match-2026-10-16.en.md). That ablation
changes old-history content, length and the position of the current events all at once, so the fact that whole-match paths differ cannot alone show a reaction to old
history content. This time the decision inputs are fixed directly, and only the public events of earlier deals are changed.

The two endpoints are still the control (original qk-both) and norm16 of the isolated short PPO; they are not the unmodified
production mainline. The endpoint SHAs are:

- control: `a3d5e42ea6f6dc9a4b514f1bce948a061ee4be0b08c376dc8ce659ccf46948c7`
- norm16: `64d3fbd56bb7ea6968a4a54b3b7fd06f9d505c844920b2aa7c8636e4bcb22bdb`

## Fixed design

- Replay waves 08–11 of the diverse frozen-opponent study, 128 matches per endpoint, 64 base seeds
  with the two teams swapping seats; these are not new independent win-rate samples. The opponents are the original u2623/u20264/u35588/u86800.
- In each match, in deals 2, 4 and 8, take the learner's first PLAY decision with at least two legal actions. A match that ended early
  has no later deals, and these deals are not manufactured; all positions actually selected are kept.
- Donors use the independent waves 00–07 and 12–15 and the same endpoint's public records, merging the earlier near-snapshot pool
  and the diverse pool, allowing the same or different opponents; the target waves 08–11 do not enter the donor pool.
  When the donor's learner team differs, the public seats are rotated by one uniformly, preserving the relative partner/opponent relations.
  From each donor match, take the window of consecutive completed deals (k = the number of completed deals of the target) with the longest token count,
  selecting windows by length only, not by model reaction or win/loss. Then, from windows that are long enough, pick one uniformly with a fixed RNG
  and take a consecutive suffix, so that the number of replaced events equals the target's old-history length exactly.
- The donor's deal indices are shifted to 0…k−1; the tokens, deal indices and phases before the current deal are replaced as a whole.
  A stricter content control is also run: the same tokens are replaced but all of the target's original deal indices and phases are kept.
- Each position independently computes four rows: original history, original history copy, equal-length donor, and equal-length donor with fixed metadata.
  The four rows use exactly the same current observation, own hand, seat, legal candidates and their order, all events
  of the current deal, total prefix length, BOS and the absolute position of the current events.
- Each condition re-encodes the full visible prefix, without reusing the pre-modification KV. The verbatim copy must have a maximum logp
  error <1e−7, and recomputing the original history against the real cache path at sampling time must give <1e−4; any failure stops the run.
- The donors have only public actions, seats, remaining card counts, deal indices and phases; they do not read hidden_counts,
  forced, other seats' observations or legal candidates. The actor uses its own hand as usual, and no
  private cards, future events of the current deal, or later records of the target match are added to the replaced history.
- TV is the change in the whole legal-action probability distribution; the change rate is whether the highest-probability action changes, not a win rate.
  A 64-seed cluster bootstrap with 10,000 resamples is used, keeping the two team seats and the deal samples of the same seed together;
  per-row means, coverage per deal, tails and maximum values are also reported, to avoid looking only at whether a whole match diverges once.

### Revision record of the length rule

Originally only the donor's first k deals were allowed. In the first round all four workers stopped on an assertion because there were not enough
different-opponent donors that were long enough; no complete analysis result was saved, and no target samples were deleted. Based on the length shortfall alone, the donor
was generalized to any window of k consecutive completed deals; the second round still had a few targets that could not be matched. It was finally widened to
all independent-seed donors in the existing near-snapshot and diverse pools, allowing the same opponent's public history from another match,
and when the teams differ only the public seat encoding is rotated. No donors were selected and no target samples deleted according to reaction size or win/loss.
The samples and logs of the two failed attempts are kept in `attempt-1-first-k-too-short/` and
`attempt-2-different-opponent-too-short/`. The official results use only the rerun that passed completely.

## Results

All four official workers exited 0, taking **63.53 seconds**, on CPU inference, with no training.
All 256 replayed match records agree with the previous FULL result, and every target deal that actually exists reached the specified
optional decision. control covers deals 2/4/8 with 128/128/101 rows, **357** in total; norm16 has
128/128/94 rows, **350** in total. The rows missing in deal 8 are all because the match had already ended, and no samples were lost to length
mismatch or numerical failure.

### Content and metadata replaced together

| Endpoint | First-choice change | Mean TV (per row) | Mean TV (per-seed means first, 95% cluster interval) | TV median / p95 / maximum |
|---|---:|---:|---:|---:|
| control | 2/357, 0.560% | 0.3216% | 0.3190% [0.2747%, 0.3653%] | 0.1688% / 1.1639% / 3.3968% |
| norm16 | 2/350, 0.571% | 0.3967% | 0.3958% [0.3436%, 0.4517%] | 0.2336% / 1.3236% / 4.7412% |

TV×100 is the percentage of probability mass redistributed; it is not an accuracy or a win-rate percentage point.
Rows with TV>1% number 28/357 and 33/350 respectively, and no row has TV>10%.
The bootstrap interval describes sampling fluctuation; the interval of a non-negative TV is not treated as a valid significance test for opponent adaptation.

### Further fixing the old history's deal indices and phases, replacing only public tokens

| Endpoint | First-choice change | Mean TV (per row) | Mean TV (per-seed means first, 95% cluster interval) |
|---|---:|---:|---:|
| control | 2/357, 0.560% | 0.4011% | 0.3971% [0.3420%, 0.4559%] |
| norm16 | 2/350, 0.571% | 0.4461% | 0.4420% [0.3837%, 0.5030%] |

Even when the round/phase label of every past token is left unchanged, a small response still appears, which shows that the
observed reaction does not come entirely from history length, current absolute position, or changes in old deal indices/phases.

The four first-choice flips are identical under the two replacements, and all occur in deal 2. The original gap between the top two probabilities
is 2.24/2.98 percentage points for control and 0.70/0.96 percentage points for norm16, so these were originally close
candidates, not large rewrites of very confident decisions. The first decision of each specified deal represents only this sampling position;
no flips in deals 4/8 does not mean all decisions in those deals are unaffected by content.

### Numerical, identity and coverage checks

- The logp difference of all 707 verbatim-copy rows is **0**; all candidate probabilities are finite.
- The maximum logp difference between fresh encoding of the original history and real KV inference: control **3.0518e−5**,
  norm16 **3.8147e−5**, both passing the 1e−4 threshold; the typical probability change from content perturbation is clearly larger.
- The endpoints, the four frozen opponents, the model source and the native extension SHAs are all unchanged before and after execution.
- The replaced old-event lengths are 59–740 for control and 62–750 for norm16; all current-deal suffixes, own
  observations and candidate order are unchanged, and the total prefixes are 63–742 and 66–755 respectively.
- The control donor near-pool/diverse-pool rows are 174/183, and norm16's are 153/197; in the diverse pool,
  donors from another match of the same opponent are 49/51 rows respectively, and the remaining donors are different models. Public-seat rotation
  to align the learner team applies to 178/181 rows respectively.
- The four new replacement-boundary tests plus the existing public-collection/ablation/diverse-selection tests total **14 passed**.

## Plain-words conclusion

**What exactly was played in the old history does make the model adjust its play probabilities slightly, but the effect is weak.**
With length, position, the current deal, and even old deal indices and phases all fixed, both endpoints still respond; however,
about 99.4% of the measured positions for each keep the same first choice, and on average only about 0.4% of the play probability is redistributed.
So we can no longer say it "does not look at content at all", nor read the previous run's fully diverging whole-match paths as a strong dependence on
history. Norm 16 did not show noticeably more first-choice changes, the two endpoints' sampled positions are not exactly the same as the donors',
and this experiment makes no causal comparison of which fix is better, let alone verifies that history brings any win-rate gain.


## Limits of interpretation

This is an offline sensitivity experiment on input content. It does not measure win rate, and it does not prove the reaction is correct, that opponent recognition was learned,
or that the architecture was fixed. A donor window cut may start in the middle of a deal; the spliced past may be inconsistent with the current level,
the previous deal's finishing order and the current observation. The fixed-metadata control may also make donor tokens inconsistent with the original phase
labels. These are all out-of-distribution interventions: a positive result only shows that the response changes with content, and a negative result also cannot
prove that all real history information is useless. Positions are only the first optional decision of each specified deal and cannot represent
all mid-game stages. Two endpoints, four opponents and a single training seed limit how far this generalizes.

## Code and artifacts

- `bench/qknorm_history_swap.py`, `tests/test_qknorm_history_swap.py`.
- `.work/qknorm-history-swap-2026-10-16/`: `protocol.json`, `source-manifest.json`,
  `launch.py`, each wave's raw samples/per-row metrics/identity records, worker logs and summaries.
- `.work/` is ignored local evidence, not a portable dependency. The samples contain the acting seat's own legal
  decision inputs, while the donors contain only public streams; the report outputs no own hands or any private opponent fields.
