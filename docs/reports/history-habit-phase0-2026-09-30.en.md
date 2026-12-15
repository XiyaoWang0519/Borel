[中文](history-habit-phase0-2026-09-30.md) | **English**

# Planted-habit diagnostic, phase 0: calibration (2026-09-30)

Status: completed, measurement only. Local CPU (Apple M4 Pro, 10 processes with 1 thread each), no training, no cloud instances, no cost. For the plan see [history-habit-diagnostic-plan-2026-09-29.md](history-habit-diagnostic-plan-2026-09-29.md). This report **does not test whether a Transformer can learn it**; it answers only: after a fixed whole-match habit is planted in an opponent, do the earlier deals provide extra information for identifying it, and does the opponent become weaker as a result.

## Method

- All four seats are u2623 (`.work/longrun-batched-eval-2026-09-29/ckpt/u2623.pt`, SHA256 `6fd3b94d…`), playing by sampling from their own softmax, with tribute by the engine heuristic (same as in training). Source `27d8dd8`.
- In each match one team is chosen at random as the "opponent", and z ∈ {−1, +1} is drawn and stays fixed for the whole match; at every play decision the opponent samples from `pi_z(a) ∝ exp(l(a) + z·b·f(a))`, and all legal candidates still take part. The other team (the observer) cannot see z.
- Three directions f: **pass** (choosing to pass when following, with a playable card available); **bomb** (bombs, straight flushes, the four-joker bomb); **lead_single** (playing a single when leading). "Has an opportunity" means that in this decision there are both candidates with f=1 and candidates with f=0.
- Inference uses the public KV cache used in training (`BatchedHistoryCache`); every 5,000 steps it is checked against a full recomputation, with a maximum difference of 7.6e-6.
- Each setting has 10 processes and 1,000 complete matches in total (about 11,000 deals, about 850 thousand play decisions). Only matches finished before the run ended are kept.
- Identifying z: at each of the observer's play decisions from the 2nd deal on, using only the opponent's decisions before it:
  - **Counting** (no model): the sign of `k − n·p̄`, where k is the number of times f was chosen, n the number of opportunities, and p̄ the pooled frequency over the other half of the matches;
  - **Ideal observer**: the sign of the exact log-likelihood ratio `Σ log pi_+(a)/pi_−(a)`. It uses u2623's probabilities under the opponent's private hand, and is an **upper bound** for any learner, not an attainable value.
  - Both are split into "this deal only" (A) and "the whole match" (B); gain = B − A, with intervals from a match-level bootstrap (2,000 resamples). "Deal start" means the observer's first decision of each deal.
- Strength: the opponent team's net levels per deal (+gain if it wins, −gain if it loses), bootstrapped by match.
- Scripts: `.work/habit-phase0-2026-09-30/` (`collect.py`, `analyze.py`, `summarize_real.sh`), raw data `out/`, results `out/real_*.json`, `out/screen.json`.

There was also one offline preliminary screen (`out/screen.json`, 1,000 unbiased matches, redrawing the opponent's f according to pi_z on the recorded positions), whose trend agrees with the table below; it assumes that positions do not change with the preference, and was used only to pick settings.

## Results

Identification accuracy (from the 2nd deal on), A → B (gain [95% interval]):

| Setting | Counting, all decisions | Counting, deal start | Ideal upper bound, all decisions |
|---|---|---|---|
| pass b=0.5 | 0.578 → 0.719 (+0.140 [0.122, 0.157]) | 0.500 → 0.717 | 0.691 → 0.940 |
| pass b=1.0 | 0.661 → 0.880 (+0.215 [0.201, 0.228]) | 0.500 → 0.867 | 0.824 → 0.993 |
| bomb b=1.0 | 0.609 → 0.760 (+0.146 [0.129, 0.163]) | 0.494 → 0.744 | 0.725 → 0.957 |
| bomb b=2.0 | 0.702 → 0.905 (+0.196 [0.184, 0.207]) | 0.499 → 0.884 | 0.859 → 0.995 |
| lead_single b=1.0 | 0.616 → 0.824 (+0.198 [0.181, 0.213]) | 0.567 → 0.815 | 0.666 → 0.936 |
| lead_single b=2.0 | 0.709 → 0.939 (+0.224 [0.214, 0.233]) | 0.621 → 0.931 | 0.775 → 0.992 |

The opponent's actual frequency of choosing f (when it has an opportunity, z=−1 / z=+1) and the opponent's net levels per deal [95% interval]:

| Setting | f frequency | All | z=−1 | z=+1 |
|---|---|---|---|---|
| Unbiased baseline | — | −0.056 [−0.113, −0.001] | — | — |
| pass b=0.5 | 0.417 / 0.467 | −0.032 [−0.091, +0.024] | −0.003 | −0.063 |
| pass b=1.0 | 0.394 / 0.494 | −0.067 [−0.126, −0.011] | −0.080 | −0.053 |
| bomb b=1.0 | 0.118 / 0.162 | +0.008 [−0.051, +0.065] | +0.076 | −0.056 |
| bomb b=2.0 | 0.101 / 0.192 | −0.083 [−0.135, −0.031] | +0.031 | −0.191 [−0.263, −0.117] |
| lead_single b=1.0 | 0.343 / 0.484 | −0.011 [−0.067, +0.044] | +0.013 | −0.038 |
| lead_single b=2.0 | 0.289 / 0.557 | −0.122 [−0.173, −0.067] | −0.057 | −0.190 [−0.269, −0.112] |

**Why the unbiased baseline is not 0.** With both teams the same u2623 and neither carrying a preference, the expectation should be 0. Computed from team 0's point of view it is −0.004 [−0.058, +0.052]; the "opponent" label is assigned at random in each match, and when the label is on team 0 and on team 1 the values are −0.060 [−0.140, +0.017] and −0.051 [−0.128, +0.030] respectively. This is most likely a fluctuation of about 2 standard deviations; so below, strength is compared against the baseline, and differences smaller than about 0.08 are not treated as distinguishable.

## Conclusions

1. **The earlier deals provide considerable extra identification information, obtainable without a model.** In all six settings, the cross-deal gain of the counting estimate lies between +0.14 and +0.22, with intervals far from 0. At the deal start, looking at this deal only is close to a blind guess (0.50–0.62), while looking at the whole match reaches 0.72–0.93. Condition (a) required by the plan holds.
2. **Most settings did not make the opponent clearly weaker.** The two pass levels, bomb b=1 and lead_single b=1 differ from the baseline by within ±0.07, which cannot be distinguished. On the z=+1 side, bomb b=2 and lead_single b=2 are about −0.19, about 0.13 below the baseline, clearly weaker, and are excluded.
3. **lead_single b=1.0 is selected as the main setting for phase 1.** Reasons: it is the hardest to recognize within one deal (the ideal upper bound looking at this deal only is 0.666, the lowest of the six settings), the cross-deal gain is the largest under the ideal upper bound (+0.266 [0.254, 0.277]), +0.198 under counting, and the opponent's strength is indistinguishable from the baseline. Alternative pass b=1.0: the counting gain is slightly larger (+0.215), but the ideal observer already has 0.824 from this deal alone, which has the "already visible within this deal" problem the plan worried about.
4. Condition (b), "knowing how much the style value is worth", was not measured in this phase, and is to be answered by the difference between ORACLE and ROUND in phase 1. The opportunities for lead_single are only about 17% of play decisions, so its exploitable value may be small; if ORACLE ≈ ROUND, switch to pass b=1.0 first and then judge.

## Limitations

- "The first 100 matches to finish" is slightly biased toward shorter matches; every setting uses the same rule, so the comparison is fair, but the absolute values may have a slight bias.
- The ideal observer uses the opponent's private hand and is only an upper bound; the counting estimate is very crude and is an easily reached lower bound. What a learner can actually reach lies between the two, and no inference is made here.
- The two opponent seats share one z; the plan did not specify this, and the simplest choice is taken here.
- Strength was measured only as "biased u2623 against unbiased u2623", and performance against other opponents was not measured.
