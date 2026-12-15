[中文](qknorm-fusion-variants-2026-10-17.md) | **English**

# Offline comparison of different fusion methods at the two endpoints (2026-10-17)

Status: **all done. With the original width and frozen weights, the influence of history content on play can be amplified; but these variants have not yet shown a stable gain in predicting public behavior, so no claim can be made that they use history better or win more.** No training, no main-line change, no new matches collected.

## Scope and variants

Follows on from [fusion isolation](qknorm-fusion-isolation-2026-10-16.en.md). The two endpoints are still control/qk-both
and norm16. All variants keep dimension 128, with no added layers, width or trainable parameters; the original
feed_forward, output_norm and legal-candidate play head are unchanged, and only the first fusion site is temporarily substituted.

The calibration means q̄/r̄ are computed only from the existing first 8 waves, 256 round-4 FULL decisions per endpoint; the
verification samples and opponent labels are not used to choose the forward rule. These means are kept only in the offline evidence directory and are not wired into
the production config or checkpoints. The reader computed from the real query always stays as it was; the intervention happens
only at the fusion stage and does not incidentally change how upstream attention reads the history.

Let q be the current query, r the actual reader, δ=r−r̄, σ the per-row standard deviation of q+r̄, and γ the weight of the
original attention_norm. The vectors after the first fusion are, respectively:

| Condition | Temporary fusion |
|---|---|
| native | LN(q+r) |
| history2 | LN(q+r̄+2δ) |
| history4 | LN(q+r̄+4δ) |
| restore_mean | LN(q+r)+γ·mean(δ)/σ |
| postnorm1 | LN(q+r̄)+γ·δ/σ |
| postnorm4 | LN(q+r̄)+4γ·δ/σ |
| query_half | LN(q̄+0.5(q−q̄)+r) |

What is amplified is therefore the content change relative to the calibration mean, keeping the reader's shared background term. restore_mean
only adds back the history-related mean; postnorm adds the history residual after normalization. All conditions pass through the original
feed-forward residual, output_norm and candidate head, and the downstream weights are not retrained for the new conditions.

The full pre-registered plan is in `.work/qknorm-fusion-variants-2026-10-17/protocol.json`.

## Two kinds of measurement

1. **Effect on actual play**: reuse the 707 same-position, equal-length fixed-metadata replacement samples, 357 for control
   and 350 for norm16, each with 64 seed clusters. The player's own hand, the public record of the current round,
   the candidates and their order, the real query, and the history length and positions are unchanged; only the old public tokens are swapped. For each
   variant record the probability TV and top-choice flips between the FULL old content and the replaced old content, and, with the original
   history, that variant's drift relative to native, its entropy and its maximum probability. Extreme samples must not be removed.
2. **Whether useful cues are kept**: reuse the existing 1,024 round-4 decision summaries, with 256 for
   calibration and 256 for verification per endpoint, and 128 verification seed clusters. For each final state a single fixed closed-form
   ridge (regularization N, scale floor .01) identifies the four known opponents, and then it is mixed with independent 256 same-hand
   first-lead questions' public reference answers, scored against independent public answers. Compare FULL−ROUND, and how
   this difference changes relative to native. True identity is used only for calibration labels and verification scoring.

For the same-hand question, a seed-cluster × question cross bootstrap with 10,000 resamples, seeds 17102741/42; for effect on play,
a seed-cluster bootstrap with 10,000 resamples, seed 17102743. All conditions are reported, and the intervals are exploratory
descriptions, not an architecture acceptance corrected for multiple testing. The existing samples had already been analyzed before, so this is not a fresh
untouched confirmation set; this round has no model training, optimizer, match-strength measurement or new games.

## Effect on play

TV×100 in the tables is the percentage of legal-action probability mass reallocated, not accuracy or win rate.
"Policy drift" is the mean TV of the new fusion relative to native under the **same original history**.

### control: 357 positions

| Variant | Mean TV from history replacement | Top choice changed by history | Mean drift from original policy | Top choice changed vs original policy |
|---|---:|---:|---:|---:|
| native | 0.401% | 2 | 0 | 0 |
| history2 | 0.797% | 4 | 0.221% | 1 |
| history4 | 1.576% | 8 | 0.662% | 2 |
| restore_mean | 0.412% | 3 | 0.043% | 0 |
| postnorm1 | 0.418% | 3 | 0.045% | 0 |
| postnorm4 | 1.649% | 7 | 0.669% | 2 |
| query_half | 0.495% | 2 | 52.312% | 207 |

### norm16: 350 positions

| Variant | Mean TV from history replacement | Top choice changed by history | Mean drift from original policy | Top choice changed vs original policy |
|---|---:|---:|---:|---:|
| native | 0.446% | 2 | 0 | 0 |
| history2 | 0.897% | 4 | 0.275% | 1 |
| history4 | 1.802% | 9 | 0.828% | 4 |
| restore_mean | 0.477% | 2 | 0.061% | 0 |
| postnorm1 | 0.484% | 2 | 0.064% | 0 |
| postnorm4 | 1.924% | 8 | 0.859% | 3 |
| query_half | 0.547% | 5 | 49.918% | 188 |

history4 increases content sensitivity at rounds 2/4/8: control goes from 0.492/0.389/0.301%
to 1.924/1.546/1.174%; norm16 goes from 0.601/0.358/0.355% to
2.451/1.444/1.406%. So the amplification does not appear at only one round number.

That history4's overall drift from the original policy averages under 1% does not mean that every single position or every per-round group
is below 1%. query_half changes the whole policy substantially, and its higher history sensitivity cannot be dressed up as
a good fusion fix; nor does this mean a drop in playing strength has been measured, as this round has no match-payoff labels.

Apart from query_half, all variants keep the mean action entropy close to native: about 0.979–0.982 for control and about 1.155
for norm16; there were no infinite values or illegal candidates. query_half's entropy is 1.340/1.697.
Full seed means, intervals, maxima and per-row results are in policy-summary.json/policy.json.

## Verification of useful cues

FULL−ROUND Brier improvement of the final state on independent public first-lead questions:

| Variant | control improvement [95% CI] | norm16 improvement [95% CI] |
|---|---:|---:|
| native | −0.000116 [−0.000507, +0.000280] | −0.000131 [−0.000475, +0.000203] |
| history2 | −0.000262 [−0.000966, +0.000449] | −0.000509 [−0.001144, +0.000104] |
| history4 | −0.000493 [−0.001601, +0.000603] | −0.001154 [−0.002243, −0.000104] |
| restore_mean | +0.000032 [−0.000331, +0.000395] | −0.000110 [−0.000494, +0.000269] |
| postnorm1 | +0.000041 [−0.000323, +0.000406] | −0.000116 [−0.000507, +0.000268] |
| postnorm4 | +0.000048 [−0.000942, +0.001007] | −0.001156 [−0.002487, +0.000144] |
| query_half | −0.000220 [−0.001192, +0.000780] | −0.000606 [−0.001394, +0.000188] |

**No variant shows a stable positive history gain at both endpoints.** In control, the change of restore_mean /
postnorm1 relative to native has a tiny nominal positive value (about +0.000148/+0.000157),
but their own FULL−ROUND intervals still span zero and norm16 does not replicate it, so they cannot be singled out and declared
a success. In norm16 the point estimates for some amplified conditions are actually worse; exploratory results over several conditions do not mean definite
harm, let alone a conclusion about playing strength.

postnorm4's sensitivity of play content is close to history4's and shows no extra advantage in useful cues.
So the larger action change is mainly consistent with "the gain amplifying the response", not with better
information fusion having been verified. Apart from query_half, the standard deviation of the calibration columns of each final state is above the readout scale floor.
query_half has 16/5 columns below .01, and its readout is also affected by this fixed scaling, so it cannot be used to
claim that it removed history information; its roughly 50% actual policy drift does not depend on this statistical readout.

## Plain-language conclusion

**Without making the model bigger, history can be made to influence play more visibly; but so far it is only more sensitive, not shown to be
more effective.** After amplifying the content change 4 times, the mean probability change caused by history replacement rises from about 0.4% to
1.6%–1.8%, and the top-choice changes go from 2 to 8/9, while the overall drift of the original policy remains small.

The gentler "keep the mean" and "add back history after normalization" bring only small changes and form no reliable predictive
gain; directly suppressing the hand branch changes the original policy substantially. There is currently no fusion
fix that can be adopted on this basis, and no evidence that model capacity must be increased. The frozen weights did not adapt to the new fusion, so this
result can only be used to screen the mechanism and cannot replace a fair training comparison or a match win-rate test.

## Checks and artifacts

- The native state matches the existing 1,024 summaries bit for bit. The native candidate logp of the 707 positions
  matches the original full path bit for bit; the original KV logp maximum error passes the <1e−4 threshold; all earlier
  native history TV and top-choice flips were reproduced. The legal-candidate probabilities of all new conditions are finite.
- All four offline workers exited 0. Three new tests verify that all variants
  agree at the calibration anchor, the mean-preserving behavior, and that verification data does not enter the anchor; together with the existing isolation/stage/swap
  tests, **15 passed** in total.
- Code: `bench/qknorm_fusion_variants.py`, `tests/test_qknorm_fusion_variants.py`.
- Evidence: in `.work/qknorm-fusion-variants-2026-10-17/`, protocol/source-manifest,
  readout-summary, policy-summary, per-round groups, per-row outputs, calibration constants and verification predictions.
- `.work/` is ignored local evidence, not a portable dependency. The endpoints, opponents, model source and native
  extension identity are unchanged before and after; opponents' private cards and forced are not read; no main-line change, no training, no follow-up jobs.
