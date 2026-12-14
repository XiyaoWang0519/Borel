[中文](qknorm-history-stages-2026-10-16.md) | **English**

# Layered diagnosis of frozen history encoding, reading and play state (2026-10-16)

Status: **The 1,024-match frozen replay and layered readouts are complete: both the encoding and the actual history reading contain cues to predictable public behavior; the linear readability of those cues becomes markedly weaker after the query fusion and normalization. This supports the explanation of weak use in the later stages; it does not prove that information is completely lost or that any one module has a bug.** The user authorized an offline judgment on whether "the information was not remembered" or "play did not use it".
No actor, critic or auxiliary head is updated, no optimizer is created, no policy is trained, and the main line is not changed.

## Question

The [equal-length swap](qknorm-history-swap-2026-10-16.en.md) already found weak content sensitivity: keeping the current
position, length, positions and all round/phase labels, and changing only old public tokens, the action distribution's mean
TV was about 0.40%/0.45%, with only two top-choice flips at each endpoint. But that result does not distinguish whether the history encoder
itself lacks information, or whether history reading and the policy mapping fail to use information that is already there.

This run uses the same offline task to check the **readable information** at different layers, without equating activation change with useful information,
and without judging that "the linear statistical probe did not read it out" means the information is completely lost.

## Samples, representations and labels

- The two frozen endpoints are still the isolated short-PPO control/qk-both and norm16, with SHAs matching last time.
- All 16×32 matches of FULL from the existing diverse opponent pool are replayed, 512 matches per endpoint. Every match record must
  equal the existing FULL result item by item; collection must not change real actions or the random-number stream.
- In each match only the learner's first PLAY decision with at least two legal actions in the 4th round is taken. The first three rounds
  have fully ended; only the prefix seen by that decision is encoded, and the 4th round's later actions are not used.
- The first 8 waves (256 matches per endpoint) calibrate the statistical readout, and the last 8 waves (256 matches, 128 seed
  clusters) are an independent check. The two teams with seats swapped under the same seed always belong to the same split.
- The baseline is the current private query, the history reading vector with only the current round retained, and the number of public
  tokens of each of the first three rounds plus the current-round prefix length, so that simple changes in deal length are not counted as a gain from new content.
- History encoding: the mean of the final encodings of old tokens, the mean of old opponent tokens, and the last old
  token, none including BOS or current-round tokens. The encoding has a causal mask, so old tokens cannot see later ones.
- History reading: the real FULL attended vector (through out_proj), and the FULL−ROUND difference.
- Play state: the real final decision state, and the FULL−ROUND difference. The intermediate states taken out by hand were checked item by item against the native function,
  and the logp error between the freshly encoded original history and the real KV must be <1e−4.
- Public positive control: the opponents' pass/single/bomb/other frequencies in the first three rounds, with a fixed .5 smoothing;
  tribute does not enter the frequencies. hidden_counts, forced or other seats' private inputs must not be read.

## Fixed statistical calibration and what "useful" means

The statistical readout is a single **closed-form ridge computation** on the old records only; it is not an added training objective for the model,
is not connected back to the actor, and does not update the neural network. The four classes of frozen-opponent labels are used as calibration labels,
and the held-out true opponent identity does not enter the predictor; it is used only for after-the-fact checking and choosing the public scoring label.
Every layer uses the same fixed parameters: training-set mean/standard deviation, a standard-deviation floor of .01, regularization N×1,
a prior intercept, and the four class prediction scores clipped to at least 1e−4 and then normalized, with no hyperparameter search.

Every layer is compared as "current baseline + this layer" against "current baseline + shuffled copy of this layer". Shuffling is done across matches
by whole seed clusters, keeping the two teams' swapped seats, with no donor of the same seed; training and test are shuffled independently. The pure
current baseline is also reported, so that no new information is claimed from added dimensions, repeated representations or differences in regularization.

Before scoring the check set, supplementary same-width standalone readouts were fixed in advance: each layer, without concatenating the current baseline, calibrates
the same ridge on its own; the old-memory control is the uniform prior and shuffled memory, and the 128-dimensional FULL reader/state control
corresponds to the 128-dimensional ROUND reader/state. This is to check information availability, and to avoid mislabeling the effective-regularization change
from repeated current representations as new information. All results are kept; 99% descriptive intervals are additionally reported,
which remains exploratory localization and not a repair acceptance corrected for multiple hypotheses.

The tasks are:

1. Whether the four known frozen opponents can be identified (chance accuracy 25%), with the four-class Brier also reported.
2. More important, whether the readout opponent probabilities help predict the play category from **the same cards and the same public starting point**:
   reusing the independently saved 256 first-lead questions, with 32 public reference answers and 32
   scoring answers per model. The inferred posterior mixes the four reference distributions, and scoring looks only at public answers.

This is the diagnostic conditioning carried over from the earlier same-card experiment: a shared reference distribution cannot be given to the actor as an online
private-card feature. It measures whether stable style information can help predict public behavior, not hand strength, reward,
adaptation in later complex positions, or whether the actor would take the right action.

Each endpoint has 128 test seed clusters (with swapped-seat teams kept together), a bootstrap of 10,000 resamples stratified by the four opponents,
crossed with resampling of the 256 public questions. All predetermined layers, baselines and shuffled controls are reported; the layered
comparison is an exploratory diagnostic, and the best one is not picked to declare the repair a success.

## Results

### Coverage and verification

All 16 workers exited 0, and collection took **177.88 seconds** on local CPU.
Both endpoints replayed all 512 FULL matches and all 512 4th-round decisions consistently, with no samples lost.
Each endpoint has 256 for calibration and 256 for checking, with 128 independent check seed clusters. All intermediate vectors and probabilities are finite.
The native decision state and the hand-tapped one agree **bit for bit**; the maximum error between the recomputed later fusion and the saved state
is also **0**. The maximum logp error between the new encoding and the real KV is **4.1962e−5** for control and
**3.8147e−5** for norm16, both passing the original 1e−4 threshold.

### The history encoding does retain useful information

The table below gives the fixed ridge results for each layer read on its own. Accuracy is the share of correct guesses of the four known opponents from the activations,
with chance at 25%; **it is not the actor's win rate**. The question error is the Brier on the independent same-card first-lead questions, lower is
better, using the same questions, reference answers and scoring answers across both endpoints.

| Readout source | control identity accuracy | norm16 identity accuracy | control question error | norm16 question error |
|---|---:|---:|---:|---:|
| No-history uniform prior | 25.00% | 25.00% | 0.300978 | 0.300978 |
| Old public play-category frequencies | 42.19% | 41.80% | 0.292294 | 0.290895 |
| Mean of all old encoded tokens | 45.70% | 47.27% | 0.287543 | 0.288019 |
| Mean of old opponent encoded tokens | 48.83% | 45.70% | 0.282943 | 0.285167 |
| Last old token | 29.30% | 30.08% | 0.304656 | 0.302239 |
| Real FULL history reading vector | 42.19% | 39.84% | 0.291456 | 0.292418 |
| ROUND history reading vector | 28.52% | 30.08% | 0.301105 | 0.300585 |
| FULL final play state | 28.91% | 26.56% | 0.300465 | 0.300851 |
| ROUND final play state | 29.69% | 29.30% | 0.300349 | 0.300720 |

The same-card error improvement of the old opponent encoding relative to the no-history prior is:

- control **+0.018035**, 95% CI [+0.013424, +0.022917], 99%
  [+0.011963, +0.024589]; the improvement relative to the shuffled old encoding is +0.021149
  [+0.015426, +0.027231].
- norm16 **+0.015811**, 95% CI [+0.011276, +0.020634], 99%
  [+0.010018, +0.022216]; the improvement relative to the shuffled old encoding is +0.016566
  [+0.011622, +0.021925].

So it is not the case that "the encoding retained none of this kind of cue". That the last token alone is hard to read does not mean
the whole encoder forgot: this architecture keeps the KV of all tokens and never required the last token
to be a single summary of the whole history. The pooling in this experiment is also an extra offline observation, not a pooling module
that the actor actually gained.

### The real reading also picks it up; the final state shows no reliable extra help

Independent question-error improvement of same-width FULL−ROUND:

| Layer | control improvement (95% CI) | norm16 improvement (95% CI) |
|---|---:|---:|
| reader | +0.009649 [+0.005379, +0.014153] | +0.008167 [+0.003687, +0.012969] |
| final state | −0.000116 [−0.000510, +0.000282] | −0.000131 [−0.000470, +0.000208] |

The reader's 99% descriptive intervals are still [+0.004081, +0.015577] and
[+0.002363, +0.014341]. The improvement relative to the shuffled reader is also positive.
Although the final state can beat "shuffling the whole state", the ROUND state already provides predictions of the same magnitude, and this shuffling result contains current deal information,
so it **cannot be used to declare that cross-round information successfully reached the policy**.
That the final state's interval contains zero also does not prove equivalence or that history is not used at all.

### Results after controlling for current information

With each layer appended on top of query + ROUND reader + length baseline, the same-card Brier improvements are as follows;
these are fixed statistical readouts under different representations, not a measure of what "percentage of information" several layers carry through.

| Appended representation | control improvement over current baseline (95% CI) | norm16 improvement over current baseline (95% CI) |
|---|---:|---:|
| Old public category frequencies | +0.004512 [+0.002893, +0.006191] | +0.003898 [+0.002100, +0.005854] |
| Mean of all old tokens | +0.008227 [+0.004582, +0.012074] | +0.009541 [+0.006051, +0.013343] |
| Mean of old opponent tokens | +0.011642 [+0.008099, +0.015450] | +0.009607 [+0.006143, +0.013375] |
| Last old token | −0.003285 [−0.005902, −0.000771] | −0.001212 [−0.003757, +0.001353] |
| FULL reader | +0.006277 [+0.002647, +0.010044] | +0.005157 [+0.001940, +0.008622] |
| reader FULL−ROUND | +0.003512 [+0.001575, +0.005585] | +0.002682 [+0.000974, +0.004537] |
| FULL state | −0.002035 [−0.003640, −0.000429] | −0.001922 [−0.004003, −0.000008] |
| state FULL−ROUND | −0.000233 [−0.002270, +0.001730] | +0.000857 [−0.001454, +0.003273] |

The gains of the old encodings and the reader both beat their respective controls with shuffled representations appended. The state's results still do not
support a reliable new gain relative to the current baseline. Dimensionality/correlation and regularization may affect the readouts, so
a negative value cannot be taken as proof that the neural network deleted information; the full conditions and all shuffled results are in summary.json.

### Exploratory breakdown: from which step does it become hard to read

After seeing the results above, the fusion was additionally recomputed from the **saved query and reader**, with no more matches played and
no weights updated. Each intermediate layer still uses the same fixed ridge, the same calibration/check split and independent
scoring on public questions. This step is after-the-fact exploratory localization and does not pose as a preregistered test of the module's root cause.

| Position | control's FULL−ROUND question-error improvement (95% CI) | norm16's improvement (95% CI) |
|---|---:|---:|
| History reader just read out | +0.009649 [+0.005379, +0.014153] | +0.008167 [+0.003687, +0.012969] |
| After query + reader addition | +0.003579 [+0.000694, +0.006500] | +0.003548 [+0.000693, +0.006558] |
| After attention_norm | −0.000433 [−0.001121, +0.000228] | −0.000609 [−0.001303, +0.000064] |
| After the feed-forward residual | −0.000083 [−0.000437, +0.000279] | −0.000143 [−0.000457, +0.000171] |
| After output_norm | −0.000116 [−0.000510, +0.000282] | −0.000131 [−0.000470, +0.000208] |

The median RMS of check-sample variation relative to the calibration mean is **31.13 / 30.38** for the query
and **0.377 / 0.459** for the reader. What is compared here is variation across samples in the same summed coordinates,
not a claim of root cause from the sizes of two raw norms; it supports the suspicion that "content variation is small, and once the current information is mixed in
it is hard to exploit". After attention_norm only 1/2 columns have a standard deviation at the .01 floor,
and the final state has 0/0 columns, so it is not the case that the final representation was all flattened by the readout's scaling floor.

**The most suspect position is the query fusion, normalization and the policy path after it.** This does not prove
that the LayerNorm implementation is wrong, that all useful information was erased, or that simply amplifying the reader would raise the win rate.
A nonlinear transformation could make a linear readout fail, and this alternative explanation must be kept.

### Plain-language conclusion

**It looks more like it was remembered and also read, but not fully used when playing.** The cues that can be read out of the encoder
help predict independent public play, and so does the real reader; after the current hand information is merged in, these cues
become markedly harder to read, and the final play state shows no reliable extra help. Combined with the earlier equal-length swap causing only
about 0.4% of probability reallocation, the current evidence narrows the suspicion to the later-stage fusion and policy use; it can no longer be
simply attributed to the history encoder not remembering at all, and it cannot be announced that an architecture problem has been found and fixed.

No training, no production source change, no long run, no automatic follow-up experiment. The closed-form statistical readouts exist only in local
analysis and are not connected back to the model. The difference between the two endpoints cannot be interpreted as the norm16 repair working; their trajectories differ,
and this run makes no comparison of playing strength or repair benefit. A different decoder was used from the earlier fixed count-table probe,
so the error-improvement numbers cannot be taken as how much better the model has learned.


## Boundaries of interpretation

- If the encoding yields a useful signal and the reading end does not: this supports a bottleneck closer to the reading, but a linear probe may
  miss nonlinear information, so it cannot prove the reading end has absolutely no information.
- If the reading end and even the final state can read it out but the action responds only weakly: this more strongly supports that information has already been delivered
  to the play path, with the weak use possibly in the policy mapping or the learning signal; it does not prove every position should change its choice.
- If the encoding itself cannot be read out: it can only be said that these fixed poolings and linear readouts did not find the information; it cannot be asserted that the
  encoder did not remember. If the positive control also fails, the diagnostic's insufficient detection power must be acknowledged first.
- The current baseline reduces the influence of the deal/hand and cannot exhaust all nonlinear confounding. The identities of the four known models are mixed with
  their play and hand strength; this is not a pure causal isolation of style. One training lineage and one training seed
  do not support generalizing to all opponents. The independent questions are first-lead questions and do not represent the information value of all middle and late game.

## Code, identity and evidence

- `bench/qknorm_history_stages.py`, `bench/qknorm_history_stage_readouts.py`;
  `bench/qknorm_history_fusion.py`; `tests/test_qknorm_history_stages.py`.
- `.work/qknorm-history-stages-2026-10-16/`: the predetermined `protocol.json`, the source and endpoint
  `source-manifest.json`, per-wave activation summaries, metadata, logs, test-set predictions and the three summaries.
- The analysis entry point first had the public-question path wrong, so the first scoring pass stopped at opening the file; after correcting it to
  `raw/questions/public_answers.npz` the scoring was run; this does not affect the completed activation collection. The source and manifest at collection time
  are saved separately as `collection-source.py` and `collection-source-manifest.json`.
- 18 related tests passed; the SHAs of all endpoints, opponents, native code and model source stayed the same before and after.
- `.work/` is ignored local evidence. The data saves only summaries of frozen layers and public scoring identifiers, and does not output
  our own or the opponents' hands; the actor uses its own decision inputs as normal.
