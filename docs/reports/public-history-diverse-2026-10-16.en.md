[中文](public-history-diverse-2026-10-16.md) | **English**

# Frozen old models with larger play differences: public-history prediction recheck (2026-10-16)

Status: **the fixed budget is complete; on an independent question set, the differences between opponents were confirmed to be significantly larger, and the public record of the first three deals gives a small predictive gain for both real later behavior and the same-deal opening questions.**
The user authorized only swapping the frozen old opponents and repeating the public-history prediction check, with no training and no change to the production implementation or main line.
It follows on from the [negative check on neighboring snapshots](public-history-predictability-2026-10-16.en.md).

## How the opponents were chosen, and how picking results was avoided

From the main lineage of self-play Transformers from the same random initialization available on this machine, eight candidates were fixed first:
u675, u2623, u9989, u20264, u35588, u58528, u73780, u86800. Each was strictly loaded and its checkpoint SHA, acting-weight SHA, configuration, lineage and update were
recorded; no MLP, hand-made style tilt, retrained model or extra supervision was used. Each model keeps its own original norm configuration and weights.

Independent screening question set: 64 opening seeds (main seed 16102691), 32 samples per candidate per question.
On each question the candidates face exactly the same deal and public initial state, and share the corresponding sampling random numbers. Only the broad classes of public actions
actually played are counted: single, bomb types, other; no private cards, candidate sets or forced flags are read.

Choosing four out of eight was enumerated, with the mean TV of each pair of candidates' per-question class distributions as the distance; first the minimum pairwise
distance among the four was maximized, then the mean pairwise distance broke ties. The selection depends only on the differences in these public answers and **does not look at history
prediction scores**. The formal prediction check uses different matches and 256 opening questions from the screening, to avoid using the same questions both to select the opponents and
to verify the differences between them.

Selected: **u2623, u20264, u35588, u86800**. On the screening set the minimum pairwise mean TV is 0.21631 and
the mean pairwise TV is 0.27979. They also differ in strength, so the effect in this round is not attributed solely to "pure style changes at the same strength".
Whether the pool is in the end more spread out than the old pool has to be rechecked on an independent formal question set.

The `47241..47244` in the data **are only four class-slot labels used for analyzer compatibility**, corresponding in order to the four old checkpoints above,
and are **not** the native snapshot identities of u94482..94488 from the previous round. Each slot's actual path, update and double SHA are saved in `selected.json` and each wave's metadata.
No true class labels are given at prediction time; the labels are only used for grouping the reference counts and for final scoring.

## What stays the same as the previous round

- Our side is still the same two frozen short-run control / norm16 endpoints, with the teams swapped on both sides; the two opponent seats
  use the same frozen old model, unchanged for the whole match. Both sides use the full public history, and the tribute heuristic is unchanged.
- 16 waves × 32 slots × 2 own-side endpoints = **1,024 complete matches**, all of which were to be completed in the first run,
  with no truncation by completion speed. Each condition-wave has at most 20,000 vector steps; each worker has 1,800 seconds.
  Four single-threaded CPU workers, no GPU, training job or automatic sample expansion.
- Same match seed 16102671: the 512 matches of waves 00-07 are used only for reference frequencies, and the 512 matches of waves 08-15
  are the independent test; the two team swaps of the same seed and both own-side endpoints are grouped together.
- The history is fixed to the first three deals, with prediction starting from deal 4. Both sides see the current deal's public position summary and the opponents' public actions
  made earlier in the current deal, and only the history version adds the first three deals' information. Four classes are analyzed: pass, single, bomb types and
  other; forced and voluntary passes are not distinguished, and the legality of private cards is not used as a condition.
- The **unchanged statistics code of the previous round** is reused: a hierarchical frequency table with 64 pseudo-counts, history likelihood divided by 8,
  a negative control of wrong history shuffled with a fixed random seed, averaging first by match and then a stratified bootstrap over seed clusters
  10,000 times. The main metric is still the Brier improvement (baseline error minus history error; only a positive value is more accurate).
- 256 independent formal same-deal questions (seed 16102677), 64 public answers per model per question, the first 32
  as reference and the last 32 as test, 65,536 answers in all. The questions and sampling seed are the same as before,
  and differ from the new pool's screening questions. The test resamples history and deal questions as crossed pairs.
- The direct behavior-residual rule added in the previous round (fixed 32 pseudo-counts) was also scheduled in advance for rechecking this round, with parameters
  unchanged. It keeps the original script's exploratory flag, serves only as a secondary diagnostic, and does not replace the main metric.

Real matches can only control the public position summary and cannot be claimed to control all unobserved private cards; the same-deal questions strictly control the
actual deal and public initial position, but only measure the stable play of the first lead in a new match, not a full counterfactual of deal 4 or an endgame.
The conclusions are also limited to the closed set of the four known candidates and coarse-grained action prediction.

## Implementation and information boundary

New entry point: [bench/public_history_diverse.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/public_history_diverse.py).
It only reads frozen checkpoints and calls the previous round's `PublicCollector` and the public-whitelist recorder; the model
plays normally with its own hand, and **the analyzer and selector use only public actions**. No private cards, legal candidates
or forced flags are read to build features, and no observation, hidden counts or candidate sets are exported. In the encoding, the eight private tribute structure bits
must be zero and are removed on export. The level takes only the previous deal's public result, and the remaining-card counts are constructed
before the target action. The sampler does not read unnecessary `hidden_counts`.

The new tests check that the difference selection excludes duplicate candidates and that the selection API does not accept prediction scores; together with the existing public-information
isolation, causal-timing, sampling and statistics-instrument checks, **11 passed**. The previous round's analysis, sampler,
native extension and production-model source SHAs all remain unchanged.

Local evidence: `.work/public-history-diverse-2026-10-16/`; this directory is ignored and is not a portable
dependency. `candidates.json`, `screen-public.npz` and `selected.json` hold the candidates and selection;
`protocol.json` fixes the formal design; `raw/` holds the whitelisted public records and completion markers.

## Results

### Completeness and independent recheck of differences

All 17 workers exited with code 0, and the formal sampling took **188.08 seconds**. All scheduled
1,024 matches, 10,351 deals and 944,584 public events were completed, with no timeouts, selection of matches by speed, or other exclusions.
The reference group is 512 matches; the independent test group is 512 matches / 128 seed clusters, scoring from deal 4 onward
**166,660 opponent public actions**, of which 24,911 were leads. The difference in action counts from the old pool comes from the differences in actual
trajectory/match length, and was not forcibly truncated to match the action counts; errors are averaged by match first.

Comparing on the same questions with the same sampling random numbers on the formal independent question set, the share of questions where at least one of the four models answers with a different action class
is **6.40%** for the old neighbor pool and **54.82%** for the new pool. The paired difference is **+48.42 pp**, with a per-question
bootstrap 95% CI **[+44.54, +52.24] pp**. This quantity is not the probability that any two players play differently,
nor whether the specific cards are exactly the same; it compares only the three broad classes single/bomb types/other.

On the formal question set the mean pairwise TV went from **0.02176 → 0.25485**, and the mean TV of the closest pair went from
**0.01642 → 0.19647**. So the larger differences still exist on the question set not used for selection, and cannot be replaced by
"the checkpoints are far apart in time" as evidence of behavioral difference.

### Main test: does adding the first three deals predict more accurately

All improvements below are defined as "common baseline error minus error with history"; only a positive value means more accurate. The baseline already uses
the current deal's public position summary and the opponents' public actions earlier in the current deal; the test is only the extra information from the first three deals.

| Test | Brier improvement | Paired 95% CI |
|---|---:|---:|
| Real matches: baseline − with first three deals | +0.00010981 | [+0.00008467, +0.00013534] |
| Real matches: shuffled history − correct history | +0.00009532 | [+0.00006115, +0.00012933] |
| Same-deal questions: same-question baseline − with first three deals | +0.00212414 | [+0.00157719, +0.00272376] |
| Same-deal questions: shuffled history − correct history | +0.00239113 | [+0.00168200, +0.00316244] |

The real-match Brier went from **0.46058704 → 0.46047723**, a relative error reduction of only about **0.024%**:
the gain is reliable but very small; it is not a 0.024 percentage point increase in play accuracy, still less a win-rate improvement.
The log-loss improvement is **+0.00025200**, 95% CI **[+0.00019156, +0.00031373]**, in the same direction.
The same-deal-question Brier went from **0.30097789 → 0.29885375**, a relative error reduction of about **0.706%**.

Inferring from the first three deals which of the four candidates it is, the accuracy is **41.02%**, paired seed-cluster 95% CI
**[36.91%, 45.12%]**; random guessing is 25%, and the old neighbor pool was 26.95%. This identification metric is a descriptive
check and cannot replace the main prediction error on later behavior. The opponent's identity was never given directly as a test input.

### Paired comparison with the previous round

Paired by the common seed, own-side endpoint and team swap; the two rounds use the same initial match seed, reference/test
split, fixed prediction formula, formal same-deal questions and sampling seed. Resampling is stratified over the four slots, preserving the pairing of the two rounds
and of the two team swaps and the two own-side endpoints.

| Change of the new pool relative to the old pool | Point estimate | Paired 95% CI |
|---|---:|---:|
| Opponent identification rate | +14.06 pp | [+8.40, +19.73] pp |
| Real-match history Brier gain | +0.00011091 | [+0.00008545, +0.00013648] |
| Same-deal-question history Brier gain | +0.00212432 | [+0.00157775, +0.00272467] |

This supports "the earlier opponents were too close to each other, an important limitation of the earlier negative check", and found predictive information in the public history
in the more spread-out frozen pool; it cannot attribute all of the change solely to pure style, since the strength of the models in the pool and the distribution of
public positions they induce also changed. The summary control in real matches and the same-deal opening control each have the scope described above.

### Scheduled secondary recheck: directly copying the first three deals' deviations is still unreliable

Using the previous round's fixed 32-pseudo-count direct residual formula, with no parameter tuning and no new matches:

| Test | Brier improvement | Paired 95% CI |
|---|---:|---:|
| Real matches: baseline − direct residual | −0.00092047 | [−0.00133694, −0.00053243] |
| Same-deal questions: baseline − direct residual | −0.00436752 | [−0.00525940, −0.00359435] |

Correct history also did not reliably beat shuffled history (real matches difference +0.00021556, CI
[−0.00033551, +0.00075722]; same-deal questions −0.00092933, CI [−0.00198898, +0.00003771]).
So this round is not "whatever they played a lot in the first three deals, just guess the same afterward"; a frequency table by candidate style combined with the current position
is useful, which does not mean that any memory rule would work.

### In plain words, and the stopping point

**This time we did find a small clue that can be verified repeatedly.** After switching to old opponents with larger differences, looking at the first three deals
makes it easier to identify the opponent and lets later play be predicted slightly more accurately; the same-deal opening control still helps, ruling out the interference of different
deals in that part of the comparison. The earlier neighboring snapshots were too alike, and did limit the test.

But the prediction improvement in real matches is very small, and this round measured an independent public statistics predictor, not the current Transformer's
ability to use history, and did not measure whether using these clues can raise the win rate. **We cannot directly declare that the model has
learned this, that the model certainly has not learned this, that norm 16 has a strength advantage, or approve continuing training.** This round did not automatically add
FULL / ROUND matches; if a next experiment is to be run, its scope should be set explicitly.

All model weights remain frozen, and the selector/analyzer did not use private cards, candidate sets or forced flags; the production implementation,
main-line checkpoints and existing jobs were unchanged. The formal sampling and the original checks all used the same local CPU / PyTorch
2.14.0 / verified native extension, with no cluster or new training job.

The evidence directory also contains `summary.json` (the original main analysis), `residual-summary.json` (the original secondary analysis),
`comparison.json` (the paired comparison of the new and old pools), `heldout-match-scores.json` (per-match scores),
`source-manifest.json`, `evidence-manifest.json` and `validation.json`.
Comparison entry point: [bench/public_history_diverse_summary.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/public_history_diverse_summary.py).

Recompute the main analysis:

```sh
OPENBLAS_NUM_THREADS=1 .work/external/danlm-venv/bin/python \
  bench/public_history_analysis.py \
  --root .work/public-history-diverse-2026-10-16/raw \
  --output .work/public-history-diverse-2026-10-16/summary.json
```
