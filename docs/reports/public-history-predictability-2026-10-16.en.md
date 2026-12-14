[中文](public-history-predictability-2026-10-16.md) | **English**

# Can the Public Plays of the First Three Deals Predict Later Behavior (2026-10-16)

Status: **complete; this set of public statistics found no stable improvement in predicting later behavior from the first three deals. The primary comparisons on both real matches and same-hand questions showed no improvement, and an exploratory rule that directly continues the first three deals' deviations actually got worse.** This work only examines predictive information; it does not test how to win more by exploiting the information, does not continue PPO or train any neural network, and does not change production implementation or checkpoints.

## Question and fixed design

This follows the [full-match FULL/ROUND ablation](qknorm-match-ablation-2026-10-16.en.md): last time the win-rate interval covered zero, so one could neither assert that the model does not use history nor that history is useless. This round asks a narrower question: can the plays already made public in the first three deals help predict the later public behavior of the same frozen opponent?

The opponents are still four frozen Transformers with a common parent, u94482, u94484, u94486, u94488; our side is the two frozen endpoints from last round, control / norm16. What was saved before were per-match results and first-deal action summaries, with no per-hand log. So we **reran the earlier 1,024 FULL matches** to record the public events afterward, without counting the rerun as new playing-strength samples; every original record of each match must be exactly identical to the original result.

- 16 waves × 32 slots × 2 endpoints = 1,024 matches. The 512 matches of waves 00–07 are used only as reference counts, and the 512 matches of waves 08–15 are used for testing. A whole match and its same-seed team-swapped counterpart, together with both of our endpoints, are grouped together; the plays of the same match are not split between the reference and test groups.
- We look only at the two opponent seats; the public behavior of the first three deals is fixed as history, and prediction starts from deal 4. Four outcome classes: pass, single, bomb-type (including straight flush and joker bomb), and other. Automatic passes also count; the `forced` flag is not read, so "many passes" cannot be directly called "holding cards but not playing, being conservative".
- The common baseline looks at the current deal's public position and the opponent behavior already made public earlier in the current deal. The extra-history version adds the first three deals' records on the same baseline. Counting is done after recording, and the prediction input does not contain the result of this play.
- The current-position strata include lead/follow, the table's pattern/card count/strength, the relationship of the holder, a summary of the four seats' public remaining card counts, progress within the current deal, deal number and public level, and the numbers of jokers/level cards already played; when a fine stratum is insufficient it falls back to a coarser one by a fixed formula. Each stratum has 64 pseudo-counts, and the history likelihood is fixed at divided by 8, to avoid treating multiple actions within the same hand as independent evidence. All settings were written to `protocol.json` before the test results were tallied.
- The reference group counts frequencies by known frozen snapshot; at test time the snapshot identity is not provided, and the four hypotheses are weighted based on public behavior only. The identity label is used only for reference grouping and final scoring, not as a test feature. There is no gradient fitting, hyperparameter search, or neural network update; this is a frequency-table analysis with a fixed formula.
- Negative control: replace the first three deals' records with those of another seed's match under the same endpoint of ours, keeping the current-deal input unchanged. The reference counts and the random shuffle plan are fixed, and the scheme is not chosen by looking at test scores.

The primary score is the four-class Brier score (the squared error of the probability prediction, lower is better). It is averaged within each match first and then across matches; we report "baseline error − error with history", and only a positive value is an improvement. The log error is a secondary metric. Paired by whole seed cluster, 10,000 bootstraps are done within the four opponent strata; the test group has 128 seed clusters in all, each containing team swap and both of our endpoints.

## How the current hand and position are ruled out

**The strata on real matches can only control the recorded summary of the public position and cannot fully control the unobserved actual hands.** Since private hands are not read, this part of the analysis cannot be advertised as having ruled out all hand confounding. For this reason a strict same-hand question control was done separately:

- 256 predetermined opening seeds, each giving the four frozen opponents exactly the same deal and public initial state. Only the public action of the first leader is observed, in three classes: single, bomb-type, and other.
- 64 independent samples per opponent per question; the first 32 are used only for reference frequencies and the last 32 are scored; different opponents on the same question use the same sampling random numbers to reduce comparison noise. 65,536 public answers in all.
- The baseline is the reference answer frequency of the same question; the history version additionally uses only the style weights inferred from the first three deals of the test matches. The deal seed is not used as a prediction feature, and no private hands or legal candidate sets are read to build the prediction table. The true opponent identity is used only to select test labels and cannot enter the weight computation.
- Here the actual hand, the table, and who is to play are all identical for the same question, which rules out differences caused by different current deals. This is a question-paired experimental control, not a predictor that can go online directly: the common baseline uses the frequency of independent reference answers to the same question. History seeds and hand questions are resampled simultaneously, and cross-paired intervals are reported.
- **This control tests only the stable play style of the frozen opponents that can transfer**: the questions are the first lead of a new match, and the model's in-match context is empty. It is not the counterfactual of deal 4 of a real match, and it cannot rule out history information that appears only in the endgame, in following, or in same-match adaptation.

## Public-information boundary and verification

The [recorder](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/public_history_probe.py) exports only a whitelist of public events: environment/deal index, public step number, seat, public remaining card count after the play, phase, the already public action encoding, and the public deal-end level result. The eight private tribute structure bits at the end of the encoding must be all zero, and are removed on export.

Normal game players still play by looking at their own cards according to the rules; **the analyzer does not read these players' observations, candidate sets, critic inputs, hidden hands, or forced flags**. The collector also drops the unnecessary read of `hidden_counts`. The before-and-after levels are taken only from the already public result of the previous deal; the remaining card count after the target action must not in turn serve as a prediction feature for the target action.

Six targeted tests: the public recorder refuses to read private attributes; the collector does not read hidden counts; the current-position features are constructed before the action and the public pass correctly closes a trick; a synthetic distinguishable play style can be recognized by the formula; identical play styles produce no identity information; and the normalization / zero-residual invariance of the appended residual formula. Together with the four checks of the original match sampler, **10 passed**. The synthetic table is only an instrument test and adds no artificial style to real matches.

This round is still four snapshots only six updates apart; the opponents' behavior may be very close. A negative result cannot be extended to all opponents or taken as proof that history has no information; a simple frequency table cannot recognize complex history relations, and the negative result cannot be attributed on its own to the original Transformer being unable to learn.

Statistics entry point: [bench/public_history_analysis.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/public_history_analysis.py). Local evidence: `.work/public-history-probe-2026-10-16/`. That directory is ignored and is not a portable dependency. The main-line training implementation is not changed, no training job is created or resumed, and no samples are added or opponent pool changed automatically based on this.

## Results

### Completeness

All 17 bounded workers exited with code 0, and the supplementary sampling took 220.99 seconds. The per-match records of the 1,024 rerun matches are all identical to the original FULL matches, covering 11,601 deals and 1,029,340 public events. The two endpoints, the owning model/cache implementation, and the native extension SHA are unchanged.

The independent test group is 512 matches / 128 seed clusters, scoring **178,737 opponent public actions** from deal 4 onward, of which 28,649 are leads. In addition there are 256 same-hand opening questions, 32,768 reference answers, and 32,768 test answers. The number of repeated samples is not treated as independent hand questions or independent history matches.

### Primary diagnostic fixed in advance

The mean Brier error on real matches: current deal only **0.47293979**, with the first three deals added **0.47294088**, almost identical; history did not make it more accurate. A positive number below means history is better:

| Test | Brier improvement | Paired 95% CI |
|---|---:|---:|
| Real matches: current-deal baseline − with first three deals | −0.00000109 | [−0.00000395, +0.00000185] |
| Real matches: shuffled history − correct history | +0.00000354 | [−0.00000112, +0.00000852] |
| Same-hand questions: same-question baseline − with first three deals | −0.00000018 | [−0.00000290, +0.00000240] |
| Same-hand questions: shuffled history − correct history | +0.00000036 | [−0.00000248, +0.00000324] |

The log-error improvement on real matches is −0.00000406, 95% CI [−0.00000967, +0.00000159], again with no evidence of improvement. These small intervals are **gain intervals of this fixed frequency-table predictor**, not the capability ceiling of all possible history predictors, nor a proof that "the information content of history is zero".

Descriptive identity-recognition check: judging which of the four neighboring snapshots it is from the first three deals alone, the accuracy is **26.95%**, with a 95% CI by seed cluster of **[23.24%, 30.86%]**, against 25% for random guessing. The mean maximum posterior probability is only 25.73%, very close to uniform four-way. So the negative primary diagnostic cannot be said to mean "a strong predictor has proven that history has no information"; it is also limited by the simple statistics and by the closed candidate set made up of four known snapshots.

Under the same questions and the same random numbers, the share of cases where at least one of the four opponents' answers falls into a different action class is **6.40%**. This shows that in this opening question bank the coarse-grained answers of the four are very close; it does **not** say that their specific plays are identical, and it does not cover following, the endgame, or complex history adaptation within the same snapshot.

### Exploratory follow-up: directly continuing behavior deviations

After seeing the negative primary diagnostic above, a [direct residual diagnostic](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/public_history_residual.py) was added, to avoid judging all history channels only by recognizing snapshot identity. For each public action of the first three deals, subtract the expectation of the current public-position baseline and accumulate separately for lead/follow; from deal 4 on, use these deviations to adjust the baseline probability directly. Fixed 32 pseudo-counts, no parameter search, no added matches, and the reference/test grouping unchanged. **This is an exploratory follow-up after seeing the main result, not a new independent confirmation experiment.**

| Test | Brier improvement | Paired 95% CI |
|---|---:|---:|
| Real matches: baseline − directly continuing first-three-deal deviations | −0.001467 | [−0.001826, −0.001110] |
| Real matches: shuffled history − correct history | +0.000463 | [−0.000060, +0.000986] |
| Same-hand questions: baseline − directly continuing first-three-deal deviations | −0.003075 | [−0.003520, −0.002686] |
| Same-hand questions: shuffled history − correct history | +0.000015 | [−0.000540, +0.000578] |

Copying the first three deals' deviations directly makes this rule's predictions worse, and the correct history is not reliably better than the shuffled history. This is consistent with mistaking the hands, positions, or sampling noise of the past few deals for stable habits, but this experiment did not separately identify these causes, so one cannot declare "real history is harmful" or "all memory methods get worse".

### In plain words, and the stopping point

**So far no stable, repeatable public clue of the form "this opponent just likes to play it this way" has been caught.** Showing this statistical tool the first three deals did not make it better at guessing later plays; having everyone answer exactly the same opening question did not improve it either; and simply carrying over past preferences even misleads the prediction. The four opponents are very close snapshots to begin with, and the test covers only action classes such as pass, single, and bomb. We cannot now pin the cause directly on the Transformer being unable to use history, nor generalize to "cross-deal history is useless in itself".

Real matches control only the summary of the public position, and same-hand questions control only the cards and position of a fresh opening; these two scopes cannot be combined into "the influence of private cards on all real later decisions has been completely ruled out". This round ends here: no training, no change to the production implementation, no automatic switching of opponents or continued sampling.

Main files in the evidence directory:

- `protocol.json`: the main design and the formulas fixed in advance.
- `raw/wave-00..15/*-public.npz`, `*-matches.json`, `complete.json`: public records, per-match replay verification, and completion markers.
- `raw/questions/public_answers.npz`: public answer classes and group counts for the same-hand questions, with no hands.
- `summary.json`: the primary diagnostic; `residual-summary.json`: the exploratory follow-up.
- `heldout-match-scores.json`: per-match scores and the ground-truth labels used only for scoring.
- `descriptive-diagnostics.json`: descriptive diagnostics of identity recognition and posterior.
- `source-manifest.json`, `evidence-manifest.json`, `validation.json`: source/evidence SHA and integrity verification.

Recompute the main analysis:

```sh
OPENBLAS_NUM_THREADS=1 .work/external/danlm-venv/bin/python \
  bench/public_history_analysis.py \
  --root .work/public-history-probe-2026-10-16/raw \
  --output .work/public-history-probe-2026-10-16/summary.json
```
