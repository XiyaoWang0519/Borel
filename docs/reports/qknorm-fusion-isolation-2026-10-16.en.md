[中文](qknorm-fusion-isolation-2026-10-16.md) | **English**

# Isolating hand fusion from normalization (2026-10-16)

Status: **offline, complete. The current evidence supports that query changes first mask the history cue, and that row-wise mean subtraction further weakens the remaining linearly readable gain; it does not support "normalization alone erases most of the history".** No training, no production behavior change, and no follow-up task.

## Scope and fixed design

Continues the [stage-by-stage check](qknorm-history-stages-2026-10-16.en.md). It still uses the same control/qk-both
and norm16 endpoints, the same old-model opponent pool and the same public-information boundary. It only reads the saved 1,024 decision summaries from deal
4, and the 707 same-position samples from the previous equal-length history replacement; no further matches are played.

Two questions are measured separately:

1. **Readability of the cross-deal useful cue**: reuse the calibration of 256 games per endpoint from the first 8 waves and the
   verification of 256 games from the last 8 waves, keeping 128 test-seed clusters and the independent 256 same-deal public first-play questions. A fixed
   closed-form ridge, regularization N, a statistical scaling floor of .01, and a preset 1e−6 sensitivity control; the
   actor, critic, auxiliary heads and any neural network are not updated, and no optimizer is created.
2. **Where the geometry of a real content change goes in the same position**: recompute the original 357/350 equal-length fixed-metadata
   replacements, fully keeping the current hand, candidates, public current deal, seat and real query. Observe along the real
   reader→query addition→attention_norm path, without depending on whether a linear probe works well.

The full prior plan is in `.work/qknorm-fusion-isolation-2026-10-16/protocol.json`.

### Factors and recovery controls

- Query factor: the real current query, or fixed to a mean computed **from the calibration set only**. The latter is
  substituted only at the fusion addition; the actual reader has already been computed with the real query and is left unchanged. This isolates
  the change of the hand branch in the addition, without mixing it with the change in the upstream attention read.
- Normalization factor: no normalization, row-wise mean subtraction only, then division by the row-wise standard deviation, and finally the learned
  gamma/beta multiply-add. All use the epsilon of the original LayerNorm.
- Auxiliary controls: the standardized representation with the original mean, scale, or both attached; also an exact
  de-normalization using the two saved statistics, then subtracting the query, to test whether the original reader can be recovered.
- Each condition calibrates the same fixed statistical readout independently; no hyperparameter picking, nothing is connected back to the actor. FULL and
  ROUND both go through the same condition, reporting the independent-question error improvement and the seed×question crossed bootstrap
  95% descriptive interval, 10,000 resamples, seeds 16102731/32.
- All multi-condition results are exploratory mechanism evidence, not an architecture acceptance after multiple-testing correction, and still less
  a verification of action correctness or win rate.

## 1. Changes in the current hand branch do mask the readable cue

The table below is the Brier improvement of FULL over ROUND on the independent public first-play questions, positive is better; it is not a win rate.

| Representation / condition | control improvement [95% CI] | norm16 improvement [95% CI] |
|---|---:|---:|
| the reader itself | +0.009649 [+0.005337, +0.014193] | +0.008167 [+0.003545, +0.012987] |
| plus the real query | +0.003579 [+0.000801, +0.006440] | +0.003548 [+0.000585, +0.006509] |
| plus the fixed-mean query | +0.009649 [+0.005337, +0.014193] | +0.008167 [+0.003545, +0.012987] |

Once the cross-sample query variation is removed, the addition no longer harms this readout, which fits the explanation that "the history is still in the mixed vector,
but the change in the current branch makes the fixed statistical readout harder to extract from it". Relative to the real query, the difference in improvement
of the fixed query is +0.006069 [+0.003242, +0.009072] and
+0.004618 [+0.001633, +0.007778].

The effect of the fixed query does not mean the actor can drop the hand input in real play. The addition itself is also
not an irreversible deletion: if the query is known separately, the reader can be subtracted back out of the sum. The current path does not
hand the query/reader to the later policy as two independent representations; it adds first and then transforms.

## 2. The extra weakening happens mainly at "mean subtraction", not the later scaling or affine

Under the real query:

| Normalization progress | control improvement [95% CI] | norm16 improvement [95% CI] |
|---|---:|---:|
| not yet normalized, query + reader | +0.003579 [+0.000801, +0.006440] | +0.003548 [+0.000585, +0.006509] |
| row-wise mean subtraction only | −0.000293 [−0.000927, +0.000322] | −0.000495 [−0.001148, +0.000147] |
| then divide by row-wise standard deviation | −0.000436 [−0.001116, +0.000228] | −0.000608 [−0.001284, +0.000059] |
| then multiply-add gamma/beta (original LN) | −0.000433 [−0.001113, +0.000231] | −0.000609 [−0.001286, +0.000060] |

Paired comparison of "how much readout gain was lost":

- Mean subtraction: control +0.003872 [+0.001262, +0.006555], norm16
  +0.004044 [+0.001351, +0.006799].
- Scale division: +0.000144 [−0.000028, +0.000320],
  +0.000112 [−0.000056, +0.000290]; no additional effect established.
- gamma/beta: about −0.000004 / +0.000001, with intervals crossing zero; no sign that it causes the main difference.
  The smallest absolute gamma values at the two endpoints are 0.05324/0.06135, so no channel is set to exactly zero.

This is a change in the readability of a specific linear readout; an interval that crosses zero does not prove there is no information, and the ratio of improvements
cannot be called "what percentage of the useful information was passed on".

## 3. The two interact, so normalization cannot be convicted on its own

With the query fixed, the history prediction advantage returns even with the original learned LayerNorm still in use:

| Statistical readout scaling floor | control original-LN improvement | norm16 original-LN improvement |
|---|---:|---:|
| original .01 | +0.006203 [+0.003177, +0.009344] | +0.005177 [+0.001971, +0.008528] |
| preset sensitivity control 1e−6 | +0.009197 [+0.005036, +0.013603] | +0.007975 [+0.003485, +0.012655] |

A small floor lets the tiny feature changes of the fixed query also be weighed equally by the statistical readout; this **changes only the scaling of the analysis**,
and does not amplify the history for the model. Under the real query, changing from .01 to 1e−6 leaves the main conclusion unchanged.

This shows that "using LayerNorm necessarily destroys the history" does not fit these controls. The change in the real query and the centering
together decide whether this thin, weak cue is easy for the later fixed readout to use, and these few differences cannot be split
into two mutually independent shares of cause.

Simply appending the original mean/scale as extra linear features to the normalized representation did not restore a reliable gain;
only performing the correct inverse transform and subtracting the query restores the reader's original result. This also hints that
"supplying two more statistics would fix the policy" received no support here.

## 4. Normalization does not geometrically erase most of the content change

Recomputed on the 707 positions of the original equal-length replacement: the same hand, the same query, the same current deal and seat,
changing only the old public history tokens. The reader change is projected onto LayerNorm's mean direction, radial
and remaining tangential directions; the three are an orthogonal squared-vector energy decomposition.

| Geometric quantity (mean of per-row proportions) | control, 357 rows | norm16, 350 rows |
|---|---:|---:|
| mean direction | 7.32% | 7.96% |
| radial | 0.58% | 0.64% |
| remaining tangential | 92.10% | 91.39% |
| energy retained after removing the overall unit scaling from the real finite change | 92.03% | 91.33% |

After directly removing the overall scale, most of the perturbation still remains. The median overall standard deviation before normalization is about
88.64/88.71, so a smaller absolute value of the normalized output is not the same as the content having been deleted.

**Vector energy is not predictive value.** A few directions may carry the cue that this statistical readout can most easily use,
and most of the remaining change may be irrelevant; it cannot be said here that "92% of the useful information is kept".
But this check is enough to argue against the simple explanation that "normalization erased most of the history content change".

The original history KV logp gates on the 707 rows all passed, with a maximum error of 3.0518e−5/3.8147e−5;
the equal-length replacement TV reproduced to <2e−5, and all first-choice changes matched the last time (2 each). The maximum error between native LN and the
double-precision decomposition was 3.0710e−6/2.9975e−6. The analytic directional decomposition is consistent with the finite change,
and the median linearization error relative to the original reader delta is 0.44%/0.46%.

## Plain-language conclusion

**It is not either-or: the hand branch first mixes the history cue until it is hard to find, and "mean subtraction" then makes the remaining cue
harder to use. Both endpoints behave the same.** After fixing the change in the hand branch, the cue can be read clearly again even after the original
normalization, so the problem cannot be put entirely on the normalization head.

The current evidence favors "the way history information is expressed and fused is unfavorable to later use", rather than "the history encoder
did not remember" or "LayerNorm miscalculates". This is still offline readability and content-perturbation evidence; it does not prove that
the information is entirely gone, that the model ought to change its actions, that removing normalization would win more, or that norm16 has fixed the problem.

## Verification, code and artifacts

- `bench/qknorm_fusion_isolation.py`: factors, fixed closed-form readout, scoring of independent public questions.
- `bench/qknorm_fusion_geometry.py`: same-position content replacement, native forward and geometry checks.
- `tests/test_qknorm_fusion_isolation.py`: mean-removal invariance, inverse-transform recovery, numerical checks of the mean/
  radial/tangential parts, exact agreement with the existing statistical readout; together with the existing stage/swap tests,
  **12 passed**.
- `.work/qknorm-fusion-isolation-2026-10-16/`: `protocol.json`,
  `source-manifest.json`, `factorial-summary.json`, `geometry-summary.json`,
  per-row geometry, verification-set predictions, logs and verification records.
- The endpoints, frozen opponents, native extension and model source SHAs stayed the same before and after. Only existing local
  artifacts were read; no opponent private cards or forced marks were read; statistical labels were used only for calibration and scoring.
- `.work/` is ignored local evidence, not a portable dependency. No training, no change to the main line, no cloud
  job submitted, and no automatic follow-up experiment. All counterfactuals are one-off representation checks.
